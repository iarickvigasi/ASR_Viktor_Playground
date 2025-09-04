from pathlib import Path
from typing import Optional
import openai
from openai import OpenAI
import logging

from .base import BaseASRAdapter, ASRConfig, TranscriptionResult

logger = logging.getLogger(__name__)


class OpenAIAdapter(BaseASRAdapter):
    
    SUPPORTED_MODELS = ["whisper-1"]
    SUPPORTED_FORMATS = [".mp3", ".mp4", ".mpeg", ".mpga", ".m4a", ".wav", ".webm"]
    MAX_FILE_SIZE_MB = 25
    
    def __init__(self, config: ASRConfig):
        super().__init__(config)
        if config.model == "default":
            config.model = "whisper-1"
        
        self.client = None
        if self.validate_config():
            self.client = OpenAI(api_key=config.api_key)
    
    def validate_config(self) -> bool:
        if not self.config.api_key:
            logger.error("OpenAI API key is required")
            return False
        
        if self.config.model not in self.SUPPORTED_MODELS:
            logger.error(f"Unsupported model: {self.config.model}. Supported models: {self.SUPPORTED_MODELS}")
            return False
        
        return True
    
    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        if not self.client:
            return self._create_result(
                text="",
                error="OpenAI client not initialized. Check API key configuration."
            )
        
        if not audio_path.exists():
            return self._create_result(
                text="",
                error=f"Audio file not found: {audio_path}"
            )
        
        file_size_mb = audio_path.stat().st_size / (1024 * 1024)
        if file_size_mb > self.MAX_FILE_SIZE_MB:
            return self._create_result(
                text="",
                error=f"File size ({file_size_mb:.2f}MB) exceeds OpenAI limit of {self.MAX_FILE_SIZE_MB}MB"
            )
        
        if audio_path.suffix.lower() not in self.SUPPORTED_FORMATS:
            return self._create_result(
                text="",
                error=f"Unsupported file format: {audio_path.suffix}. Supported formats: {self.SUPPORTED_FORMATS}"
            )
        
        try:
            with open(audio_path, "rb") as audio_file:
                
                transcription_params = {
                    "file": audio_file,
                    "model": self.config.model,
                }
                
                if self.config.language:
                    transcription_params["language"] = self.config.language
                
                if "response_format" in self.config.additional_params:
                    transcription_params["response_format"] = self.config.additional_params["response_format"]
                
                if "prompt" in self.config.additional_params:
                    transcription_params["prompt"] = self.config.additional_params["prompt"]
                
                if "temperature" in self.config.additional_params:
                    transcription_params["temperature"] = self.config.additional_params["temperature"]
                
                result, processing_time = self._measure_time(
                    self.client.audio.transcriptions.create,
                    **transcription_params
                )
                
                metadata = {
                    "file_size_mb": file_size_mb,
                    "file_format": audio_path.suffix,
                    "language": self.config.language,
                }
                
                if hasattr(result, 'segments'):
                    metadata["segments"] = result.segments
                
                return self._create_result(
                    text=result.text.strip(),
                    processing_time=processing_time,
                    metadata=metadata
                )
                
        except openai.AuthenticationError as e:
            return self._create_result(
                text="",
                error=f"Authentication failed: {str(e)}"
            )
        except openai.RateLimitError as e:
            return self._create_result(
                text="",
                error=f"Rate limit exceeded: {str(e)}"
            )
        except Exception as e:
            logger.exception(f"Error transcribing with OpenAI: {e}")
            return self._create_result(
                text="",
                error=f"Transcription failed: {str(e)}"
            )