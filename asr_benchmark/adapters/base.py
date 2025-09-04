from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Any, Optional, List
from pathlib import Path
import time


@dataclass
class TranscriptionResult:
    text: str
    confidence: Optional[float] = None
    duration_seconds: float = 0.0
    processing_time_seconds: float = 0.0
    provider: str = ""
    model: str = ""
    metadata: Dict[str, Any] = None
    error: Optional[str] = None
    
    def __post_init__(self):
        if self.metadata is None:
            self.metadata = {}


@dataclass
class ASRConfig:
    api_key: Optional[str] = None
    model: str = "default"
    language: Optional[str] = "en"
    additional_params: Dict[str, Any] = None
    
    def __post_init__(self):
        if self.additional_params is None:
            self.additional_params = {}


class BaseASRAdapter(ABC):
    
    def __init__(self, config: ASRConfig):
        self.config = config
        self.provider_name = self.__class__.__name__.replace("Adapter", "")
        
    @abstractmethod
    def transcribe(self, audio_path: Path) -> TranscriptionResult:
        pass
    
    @abstractmethod
    def validate_config(self) -> bool:
        pass
    
    def batch_transcribe(self, audio_paths: List[Path]) -> List[TranscriptionResult]:
        results = []
        for audio_path in audio_paths:
            results.append(self.transcribe(audio_path))
        return results
    
    def _measure_time(self, func, *args, **kwargs):
        start_time = time.time()
        result = func(*args, **kwargs)
        processing_time = time.time() - start_time
        return result, processing_time
    
    def _create_result(
        self, 
        text: str,
        confidence: Optional[float] = None,
        processing_time: float = 0.0,
        metadata: Dict[str, Any] = None,
        error: Optional[str] = None
    ) -> TranscriptionResult:
        return TranscriptionResult(
            text=text,
            confidence=confidence,
            processing_time_seconds=processing_time,
            provider=self.provider_name,
            model=self.config.model,
            metadata=metadata or {},
            error=error
        )