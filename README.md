# Weather Agent with Pydantic AI & Gemini

An intelligent weather assistant built with **Pydantic AI**, **Google Gemini**, and real weather APIs. This project demonstrates modern AI agent architecture with robust error handling, fallback strategies, and educational documentation.

## 🌟 Features

- **Natural Language Processing**: Ask weather questions in plain English
- **Real Weather Data**: Integrates with OpenWeatherMap and WeatherAPI.com
- **Smart Geocoding**: Uses OpenCage and Nominatim for accurate location lookup
- **LLM-Powered Intent Detection**: Gemini analyzes user queries for better understanding
- **Web Interface**: Modern Gradio UI for easy interaction
- **Robust Fallbacks**: Graceful degradation when APIs fail
- **Educational**: Extensively commented code for learning AI agent development

## 🚀 Quick Start

### Prerequisites
- Python 3.11+
- API keys (see Setup section)

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/weather-agent.git
cd weather-agent
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up environment variables:
```bash
cp .env.example .env
# Edit .env with your API keys
```

4. Run the application:
```bash
# Web interface
python weather_agent_gradio.py

# Command line
python weather_agent.py
```

## 🔧 Setup & Configuration

### Required API Keys

Create a `.env` file with the following API keys:

```env
# Required: Google Gemini API
GEMINI_API_KEY="your_gemini_api_key_here"

# Weather APIs (choose one or both for redundancy)
WEATHER_API_KEY="your_openweathermap_or_weatherapi_key"

# Geocoding APIs (optional, has free fallbacks)
GEO_API_KEY="your_opencage_api_key"

# Optional: For future OpenAI integration
OPENAI_API_KEY="your_openai_key"
```

### Getting API Keys

1. **Gemini API** (Required): [Google AI Studio](https://makersuite.google.com/app/apikey)
2. **Weather APIs**:
   - [OpenWeatherMap](https://openweathermap.org/api) - 1,000 calls/day free
   - [WeatherAPI.com](https://weatherapi.com) - 1M calls/month free
3. **Geocoding** (Optional):
   - [OpenCage](https://opencagedata.com) - 2,500 requests/day free
   - Nominatim (free, no key required)

## 🏗️ Architecture

### Core Components

- **WeatherAgent**: Custom agent class with tool orchestration
- **LLM Intent Detection**: Uses Gemini for natural language understanding
- **Tool Registry**: Modular tool system for easy extension
- **Multi-API Integration**: Real weather and geocoding services
- **Gradio Interface**: User-friendly web UI

### Technology Stack

- **AI Framework**: Pydantic AI 0.4.7
- **LLM**: Google Gemini 1.5-flash
- **Web UI**: Gradio 5.38.2
- **HTTP Client**: httpx (async)
- **Data Validation**: Pydantic
- **Observability**: Logfire

## 📖 Usage Examples

### Web Interface
1. Run `python weather_agent_gradio.py`
2. Open http://localhost:7860
3. Ask questions like:
   - "What's the weather in Tokyo?"
   - "Will it rain tomorrow in London?"
   - "Compare weather in Miami and Toronto"

### Command Line
```python
python weather_agent.py
```

### API Integration
```python
from weather_agent import weather_agent, Deps
from httpx import AsyncClient

async with AsyncClient() as client:
    deps = Deps(client=client)
    weather_agent.deps = deps
    
    result = await weather_agent.run("What's the weather in Paris?")
    print(result)
```

## 🛠️ Development

### Project Structure
```
weather-agent/
├── weather_agent.py          # Core agent implementation
├── weather_agent_gradio.py   # Web interface
├── requirements.txt          # Dependencies
├── .env.example             # Environment template
├── .gitignore              # Git ignore rules
└── README.md               # This file
```

### Key Learning Points

1. **Agent Architecture**: Custom agent implementation without framework lock-in
2. **Intent Detection**: LLM-based vs keyword-based approaches
3. **Tool Orchestration**: Dynamic function calling and registration
4. **Error Handling**: Graceful degradation and fallback strategies
5. **API Integration**: Real-world service integration patterns

### Extending the Agent

Add new tools by implementing functions and registering them:

```python
async def get_forecast(deps: Deps, location: str, days: int) -> dict:
    """Get weather forecast for multiple days"""
    # Implementation here
    pass

# Register the tool
weather_agent.tool(get_forecast)
```

## 🧪 Testing

The project includes extensive logging and debugging features:

- Real-time API call monitoring
- Coordinate validation
- Data source transparency
- Fallback mechanism testing

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Add tests for new functionality
4. Submit a pull request

## 📝 License

MIT License - see LICENSE file for details

## 🎓 Educational Use

This project is designed as a learning resource for:
- AI agent development
- Multi-API integration
- Error handling patterns
- Modern Python async programming
- Production-ready AI applications

## 🔮 Future Enhancements

- [ ] Weather forecast support (multi-day)
- [ ] Historical weather data
- [ ] Weather alerts and notifications
- [ ] Additional LLM providers
- [ ] Voice interface
- [ ] Mobile app integration

## 📞 Support

For questions or issues:
1. Check the extensive code comments
2. Review the terminal debugging output
3. Open an issue on GitHub

---

**Built with ❤️ for learning modern AI agent development**

1. Install dependencies:
   ```
   pip install python-dotenv httpx pydantic-ai logfire openai gradio
   ```

2. Make sure your `.env` file contains the following API keys:
   ```
   OPENAI_API_KEY=your_openai_api_key
   WEATHER_API_KEY=your_weather_api_key
   GEO_API_KEY=your_geo_api_key
   ```

## Running the Application

### Command Line Interface
```
python weather_agent.py
```

### Gradio Web Interface
```
python weather_agent_gradio.py
```

## Features

- Get weather information for any location
- Uses OpenAI's GPT models to understand natural language queries
- Provides temperature and weather descriptions