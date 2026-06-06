from dotenv import load_dotenv
import os

load_dotenv()
print(os.getenv("OPENWEATHER_API_KEY"))
