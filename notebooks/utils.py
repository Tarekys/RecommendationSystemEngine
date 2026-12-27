from pydantic_settings import BaseSettings
import os

class Settings(BaseSettings):
    # Database
    DATABASE_URL: str

    class Config:
        env_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), '.env')

def get_settings():
    return Settings()