"""Weather agent using Pydantic AI with Google Gemini as the LLM provider."""

from __future__ import annotations as _annotations

import asyncio
import os
from dataclasses import dataclass
from typing import Any
from dotenv import load_dotenv
import sys

# Load environment variables from .env file
print("Current working directory:", os.getcwd())
dotenv_path = os.path.join(os.getcwd(), '.env')
print(f"Looking for .env file at: {dotenv_path}")
print(f"File exists: {os.path.exists(dotenv_path)}")

load_dotenv(dotenv_path)

# Print environment variables (without revealing full API key)
gemini_key = os.getenv('GEMINI_API_KEY')
weather_key = os.getenv('WEATHER_API_KEY')
geo_key = os.getenv('GEO_API_KEY')

print(f"GEMINI_API_KEY found: {'Yes' if gemini_key else 'No'}")
print(f"WEATHER_API_KEY found: {'Yes' if weather_key else 'No'}")
print(f"GEO_API_KEY found: {'Yes' if geo_key else 'No'}")

import logfire
from httpx import AsyncClient
from pydantic import BaseModel
from pydantic_ai import Agent, RunContext

# 'if-token-present' means nothing will be sent (and the example will work) if you don't have logfire configured
logfire.configure(send_to_logfire='if-token-present')
logfire.instrument_pydantic_ai()


@dataclass
class Deps:
    """
    Learning Point: Dependencies Pattern in Pydantic AI
    
    The Deps class holds resources that your agent's tools need.
    This is passed to every tool function call, allowing tools to access:
    - HTTP clients for API calls
    - Database connections
    - Configuration settings
    - Any other shared resources
    """
    client: AsyncClient

# Set API keys in environment variables
# Learning Point: Pydantic AI agents need API keys in environment variables
# The agent will automatically detect and use the appropriate provider based on the model string
os.environ["GOOGLE_API_KEY"] = gemini_key

# Create weather agent with Gemini
# Learning Point: Custom Model Integration
# When pydantic-ai doesn't support your preferred model provider,
# you can still use it by integrating the model manually or using a supported provider as a bridge

# For now, let's create a simple function-based approach to demonstrate the concepts
# without relying on pydantic-ai's built-in model support

import google.generativeai as genai

# Configure Gemini directly
genai.configure(api_key=gemini_key)
gemini_model = genai.GenerativeModel('gemini-1.5-flash')

print("✅ Configured Gemini model directly")


class LatLng(BaseModel):
    """
    Learning Point: Pydantic Models for Type Safety
    
    Pydantic models ensure type safety and automatic validation.
    The agent's tools return structured data, not just strings.
    """
    lat: float
    lng: float


# Create a custom weather agent class to demonstrate core concepts
# Learning Point: Understanding Agent Architecture
# Even without pydantic-ai's built-in model support, we can build agents manually

class WeatherAgent:
    """
    Learning Point: Custom Agent Implementation
    
    This shows the core components of an AI agent:
    1. A language model for reasoning
    2. A set of tools the agent can use
    3. A way to orchestrate tool calls based on user input
    """
    
    def __init__(self, model, deps: Deps):
        self.model = model
        self.deps = deps
        self.tools = {}
    
    def tool(self, func):
        """Decorator to register tools with the agent"""
        self.tools[func.__name__] = func
        return func
    
    async def run(self, prompt: str):
        """
        Learning Point: Agent Execution Loop with LLM-Based Intent Detection
        
        Instead of keyword matching, we use the LLM itself to understand intent.
        This is more robust and can handle natural language variations.
        """
        print(f"🤖 Agent received prompt: {prompt}")
        
        # Learning Point: LLM-Based Intent Detection
        # Let Gemini determine if this is a weather query and extract locations
        intent_prompt = f"""
        Analyze this user query: "{prompt}"
        
        Respond with JSON in this exact format:
        {{
            "is_weather_query": true/false,
            "locations": ["city1", "city2"],
            "query_type": "current_weather" or "forecast" or "other"
        }}
        
        Examples:
        - "What's the weather in Miami?" -> {{"is_weather_query": true, "locations": ["Miami"], "query_type": "current_weather"}}
        - "Will it rain tomorrow in Toronto?" -> {{"is_weather_query": true, "locations": ["Toronto"], "query_type": "forecast"}}
        - "How are you?" -> {{"is_weather_query": false, "locations": [], "query_type": "other"}}
        """
        
        try:
            intent_response = self.model.generate_content(intent_prompt)
            # Extract JSON from response (handle potential markdown formatting)
            intent_text = intent_response.text.strip()
            if "```json" in intent_text:
                intent_text = intent_text.split("```json")[1].split("```")[0].strip()
            elif "```" in intent_text:
                intent_text = intent_text.split("```")[1].split("```")[0].strip()
            
            import json
            intent_data = json.loads(intent_text)
            print(f"🧠 Intent analysis: {intent_data}")
            
        except Exception as e:
            print(f"⚠️ Intent analysis failed: {e}, falling back to keyword detection")
            # Fallback to keyword detection
            weather_keywords = ["weather", "rain", "sunny", "cloudy", "temperature", "forecast", "storm", "snow", "wind"]
            is_weather_query = any(keyword in prompt.lower() for keyword in weather_keywords)
            intent_data = {
                "is_weather_query": is_weather_query,
                "locations": self._extract_locations(prompt),
                "query_type": "forecast" if any(word in prompt.lower() for word in ["tomorrow", "forecast", "will"]) else "current_weather"
            }
        
        if intent_data["is_weather_query"]:
            locations = intent_data["locations"]
            
            if locations:
                results = []
                for location in locations:
                    print(f"🔧 Using get_lat_lng tool for: {location}")
                    coords = await self.tools['get_lat_lng'](self.deps, location)
                    print(f"📍 Got coordinates: {coords}")
                    
                    print(f"🌤️ Using get_weather tool for coordinates: {coords.lat}, {coords.lng}")
                    weather = await self.tools['get_weather'](self.deps, coords.lat, coords.lng)
                    print(f"🌡️ Got weather: {weather}")
                    
                    results.append(f"{location}: {weather['temperature']}, {weather['description']}")
                
                # Generate response based on query type
                context = f"Weather data: {'; '.join(results)}"
                
                if intent_data["query_type"] == "forecast":
                    response_prompt = f"""Based on this current weather data: {context}, 
                    respond to the user's question: "{prompt}". 
                    Important: This is current weather data, not real forecast data. 
                    Provide the current conditions and clearly explain that for tomorrow's forecast, 
                    they should check a real weather service like Weather.com or AccuWeather.
                    Be helpful but honest about limitations."""
                else:
                    response_prompt = f"""Based on this weather data: {context}, 
                    provide a concise response for: "{prompt}".
                    Be natural and helpful."""
                
                response = self.model.generate_content(response_prompt)
                return response.text
            else:
                return "I couldn't identify any locations in your request. Could you please specify a city or location?"
        
        else:
            # For non-weather queries, just use Gemini directly
            response = self.model.generate_content(prompt)
            return response.text
    
    def _extract_locations(self, prompt: str) -> list[str]:
        """
        Learning Point: Location Extraction Logic
        
        This is a simple pattern-matching approach. In a production system,
        you might use Named Entity Recognition (NER) or more sophisticated NLP.
        """
        # Convert to lowercase for matching
        prompt_lower = prompt.lower()
        
        # Common location patterns and known cities
        known_cities = [
            'london', 'paris', 'tokyo', 'sydney', 'toronto', 'new york', 'miami', 
            'wiltshire', 'chicago', 'berlin', 'madrid', 'rome', 'amsterdam',
            'bangkok', 'seoul', 'mumbai', 'cairo', 'moscow', 'beijing',
            'los angeles', 'san francisco', 'boston', 'washington', 'atlanta'
        ]
        
        found_locations = []
        for city in known_cities:
            if city in prompt_lower:
                # Capitalize the first letter of each word
                found_locations.append(city.title())
        
        return found_locations

# Create our custom weather agent
weather_agent = WeatherAgent(gemini_model, None)  # We'll pass deps later

print("✅ Created custom weather agent")


# Tool registration functions - these will be bound to the agent
async def get_lat_lng(deps: Deps, location_description: str) -> LatLng:
    """
    Learning Point: Real vs Demo Geocoding APIs
    
    Demo APIs return random data for educational purposes.
    Real geocoding requires actual geocoding services.
    """
    
    # Try real geocoding first with OpenCage (free tier available)
    try:
        geo_api_key = os.getenv('GEO_API_KEY')
        
        if geo_api_key and len(geo_api_key) > 10:  # Valid key format
            print(f"🌍 Attempting real geocoding for: {location_description}")
            
            # Try OpenCage Geocoding API
            geocoding_url = "https://api.opencagedata.com/geocode/v1/json"
            params = {
                'q': location_description,
                'key': geo_api_key,
                'limit': 1,
                'no_annotations': 1
            }
            
            response = await deps.client.get(geocoding_url, params=params)
            
            if response.status_code == 200:
                data = response.json()
                if data['results']:
                    coords = data['results'][0]['geometry']
                    real_coords = LatLng(lat=coords['lat'], lng=coords['lng'])
                    print(f"🗺️ Got REAL coordinates from OpenCage: {real_coords}")
                    return real_coords
                else:
                    print(f"⚠️ No results found for '{location_description}'")
            else:
                print(f"⚠️ OpenCage API error: {response.status_code}")
                
            # Try alternative: Nominatim (free, no key required)
            print(f"🔄 Trying Nominatim geocoding...")
            nominatim_url = "https://nominatim.openstreetmap.org/search"
            params = {
                'q': location_description,
                'format': 'json',
                'limit': 1
            }
            headers = {'User-Agent': 'WeatherAgent/1.0'}
            
            response = await deps.client.get(nominatim_url, params=params, headers=headers)
            
            if response.status_code == 200:
                data = response.json()
                if data:
                    real_coords = LatLng(lat=float(data[0]['lat']), lng=float(data[0]['lon']))
                    print(f"🗺️ Got REAL coordinates from Nominatim: {real_coords}")
                    return real_coords
                else:
                    print(f"⚠️ Nominatim: No results for '{location_description}'")
            else:
                print(f"⚠️ Nominatim API error: {response.status_code}")
                
    except Exception as e:
        print(f"⚠️ Real geocoding failed: {e}")
    
    # Fallback to hardcoded coordinates for common cities
    city_coordinates = {
        'miami': {'lat': 25.7617, 'lng': -80.1918},
        'toronto': {'lat': 43.6532, 'lng': -79.3832},
        'london': {'lat': 51.5074, 'lng': -0.1278},
        'paris': {'lat': 48.8566, 'lng': 2.3522},
        'tokyo': {'lat': 35.6762, 'lng': 139.6503},
        'sydney': {'lat': -33.8688, 'lng': 151.2093},
        'new york': {'lat': 40.7128, 'lng': -74.0060},
        'wiltshire': {'lat': 51.3500, 'lng': -1.9900},
        'chicago': {'lat': 41.8781, 'lng': -87.6298},
        'berlin': {'lat': 52.5200, 'lng': 13.4050},
        'madrid': {'lat': 40.4168, 'lng': -3.7038},
        'rome': {'lat': 41.9028, 'lng': 12.4964},
        'amsterdam': {'lat': 52.3676, 'lng': 4.9041},
        'bangkok': {'lat': 13.7563, 'lng': 100.5018},
        'seoul': {'lat': 37.5665, 'lng': 126.9780},
        'mumbai': {'lat': 19.0760, 'lng': 72.8777},
        'cairo': {'lat': 30.0444, 'lng': 31.2357},
        'moscow': {'lat': 55.7558, 'lng': 37.6176},
        'beijing': {'lat': 39.9042, 'lng': 116.4074},
        'los angeles': {'lat': 34.0522, 'lng': -118.2437},
        'san francisco': {'lat': 37.7749, 'lng': -122.4194},
        'boston': {'lat': 42.3601, 'lng': -71.0589},
        'washington': {'lat': 38.9072, 'lng': -77.0369},
        'atlanta': {'lat': 33.7490, 'lng': -84.3880},
        'dubai': {'lat': 25.2048, 'lng': 55.2708},
        'seattle': {'lat': 47.6062, 'lng': -122.3321},
        'las vegas': {'lat': 36.1699, 'lng': -115.1398},
        'phoenix': {'lat': 33.4484, 'lng': -112.0740},
        'denver': {'lat': 39.7392, 'lng': -104.9903}
    }
    
    # Normalize the location name
    location_key = location_description.lower().strip()
    
    if location_key in city_coordinates:
        coords = city_coordinates[location_key]
        print(f"� Using hardcoded coordinates for {location_description}: {coords}")
        return LatLng(lat=coords['lat'], lng=coords['lng'])
    else:
        # Last resort: demo API (returns random data) with clear warning
        print(f"🎲 WARNING: Unknown city '{location_description}', demo API returns RANDOM coordinates!")
        r = await deps.client.get(
            'https://demo-endpoints.pydantic.workers.dev/latlng',
            params={'location': location_description},
        )
        r.raise_for_status()
        fake_coords = LatLng.model_validate_json(r.content)
        print(f"🎭 Demo API returned FAKE coordinates: {fake_coords}")
        return fake_coords


async def get_weather(deps: Deps, lat: float, lng: float) -> dict[str, Any]:
    """
    Learning Point: Real Weather API Integration
    
    Now using OpenWeatherMap API for real current weather data.
    Falls back to geographic simulation if API fails.
    """
    
    # Try to get real weather data from WeatherAPI.com (alternative)
    try:
        # Use the WEATHER_API_KEY from environment variables
        weather_api_key = os.getenv('WEATHER_API_KEY')
        
        if weather_api_key and weather_api_key != 'your_new_openweathermap_api_key_here':
            print(f"🌐 Attempting to fetch real weather data for coordinates: {lat}, {lng}")
            
            # Try OpenWeatherMap first
            if len(weather_api_key) == 32:  # OpenWeatherMap keys are typically 32 chars
                weather_url = f"https://api.openweathermap.org/data/2.5/weather"
                params = {
                    'lat': lat,
                    'lon': lng,
                    'appid': weather_api_key,
                    'units': 'metric'  # Celsius
                }
                
                response = await deps.client.get(weather_url, params=params)
                
                if response.status_code == 200:
                    weather_data = response.json()
                    temperature = round(weather_data['main']['temp'])
                    description = weather_data['weather'][0]['description']
                    
                    real_weather = {
                        'temperature': f'{temperature} °C',
                        'description': description,
                    }
                    print(f"🌤️ Got REAL weather data from OpenWeatherMap: {real_weather}")
                    return real_weather
                else:
                    print(f"⚠️ OpenWeatherMap API failed: {response.status_code}: {response.text}")
            
            # Try WeatherAPI.com as alternative
            print(f"🔄 Trying WeatherAPI.com...")
            weather_url = f"http://api.weatherapi.com/v1/current.json"
            params = {
                'key': weather_api_key,
                'q': f"{lat},{lng}",
                'aqi': 'no'
            }
            
            response = await deps.client.get(weather_url, params=params)
            
            if response.status_code == 200:
                weather_data = response.json()
                temperature = round(weather_data['current']['temp_c'])
                description = weather_data['current']['condition']['text'].lower()
                
                real_weather = {
                    'temperature': f'{temperature} °C',
                    'description': description,
                }
                print(f"🌤️ Got REAL weather data from WeatherAPI.com: {real_weather}")
                return real_weather
            else:
                print(f"⚠️ WeatherAPI.com returned status {response.status_code}: {response.text}")
                
        else:
            print(f"⚠️ No valid weather API key found. Using simulated data.")
            
    except Exception as e:
        print(f"⚠️ Real weather API failed: {e}. Falling back to simulation.")
    
    # Fallback to geographic simulation
    print(f"🎲 Using simulated weather based on geography")
    
    # Determine rough climate zone based on latitude
    abs_lat = abs(lat)
    
    # Tropical (0-23.5°)
    if abs_lat <= 23.5:
        base_temp = 28
        descriptions = ['sunny', 'partly cloudy', 'thunderstorms', 'humid']
    # Subtropical (23.5-35°)
    elif abs_lat <= 35:
        base_temp = 22
        descriptions = ['sunny', 'partly cloudy', 'cloudy', 'light rain']
    # Temperate (35-50°)
    elif abs_lat <= 50:
        base_temp = 15
        descriptions = ['partly cloudy', 'cloudy', 'light rain', 'overcast']
    # Cold (50-66.5°)
    elif abs_lat <= 66.5:
        base_temp = 5
        descriptions = ['cloudy', 'overcast', 'light snow', 'cold']
    # Polar (66.5°+)
    else:
        base_temp = -10
        descriptions = ['overcast', 'snow', 'blizzard', 'freezing']
    
    # Add some randomness but keep it realistic
    import random
    temp_variation = random.randint(-5, 5)
    temperature = base_temp + temp_variation
    description = random.choice(descriptions)
    
    # Call the demo API for comparison (but we'll use our realistic data)
    try:
        temp_response, descr_response = await asyncio.gather(
            deps.client.get(
                'https://demo-endpoints.pydantic.workers.dev/number',
                params={'min': 10, 'max': 30},
            ),
            deps.client.get(
                'https://demo-endpoints.pydantic.workers.dev/weather',
                params={'lat': lat, 'lng': lng},
            ),
        )
        demo_temp = temp_response.text
        demo_desc = descr_response.text
        print(f"🎲 Demo API returned: {demo_temp}°C, {demo_desc} (ignoring this)")
    except Exception as e:
        print(f"⚠️ Demo API failed: {e}")
    
    # Return our simulated weather
    simulated_weather = {
        'temperature': f'{temperature} °C',
        'description': description,
    }
    print(f"🌍 Generated simulated weather based on geography: {simulated_weather}")
    
    return simulated_weather

# Register tools with the agent
weather_agent.tool(get_lat_lng)
weather_agent.tool(get_weather)

async def test_gemini_connection():
    """Test the connection to Gemini API and print the result."""
    print("\nTesting Gemini API connection...")
    try:
        import google.generativeai as genai
        genai.configure(api_key=gemini_key)
        
        # List available models first
        print("Available models:")
        for model in genai.list_models():
            print(f"  - {model.name}")
        
        # Try different model names
        try:
            model = genai.GenerativeModel('gemini-1.5-flash')
            response = model.generate_content("Hello, this is a test.")
            print("✅ Successfully connected to Gemini API with gemini-1.5-flash")
            print(f"Response: {response.text}")
            return True
        except Exception as e1:
            print(f"Failed with gemini-1.5-flash: {e1}")
            try:
                model = genai.GenerativeModel('gemini-pro')
                response = model.generate_content("Hello, this is a test.")
                print("✅ Successfully connected to Gemini API with gemini-pro")
                print(f"Response: {response.text}")
                return True
            except Exception as e2:
                print(f"Failed with gemini-pro: {e2}")
                return False
    except Exception as e:
        print(f"❌ Failed to connect to Gemini API: {e}")
        return False

async def main():
    """
    Learning Point: Agent Execution Flow
    
    This demonstrates the typical pattern for running an AI agent:
    1. Test the underlying API connection
    2. Create dependencies (HTTP client, DB connections, etc.)
    3. Run the agent with a prompt and dependencies
    4. The agent will automatically decide which tools to call based on the prompt
    """
    # Test Gemini API connection first
    connection_success = await test_gemini_connection()
    if not connection_success:
        print("Please fix your Gemini API key or billing issues before continuing.")
        return
    
    # Create HTTP client for the agent's tools to use
    async with AsyncClient() as client:
        # Add observability to HTTP requests (optional)
        logfire.instrument_httpx(client, capture_all=True)
        
        # Create dependencies object - this gets passed to every tool call
        deps = Deps(client=client)
        weather_agent.deps = deps  # Set dependencies on our custom agent
        
        # Run the agent with a complex query that requires multiple tool calls
        print("\n" + "="*50)
        print("RUNNING WEATHER AGENT")
        print("="*50)
        
        result = await weather_agent.run(
            'What is the weather like in London and in Wiltshire?'
        )
        
        print("\n" + "="*50)
        print("AGENT RESPONSE:")
        print("="*50)
        print(result)


if __name__ == '__main__':
    asyncio.run(main())