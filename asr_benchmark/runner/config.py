from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional
from pathlib import Path
import json
import os
from dotenv import load_dotenv


@dataclass
class BenchmarkConfig:
    data_dir: Path
    results_dir: Path
    ground_truth_file: Optional[Path] = None
    
    providers: List[str] = field(default_factory=lambda: ["openai"])
    
    provider_configs: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    
    metric_config: Dict[str, Any] = field(default_factory=lambda: {
        "normalize": True,
        "words_to_filter": []
    })
    
    preprocessing: List[Dict[str, Any]] = field(default_factory=list)
    
    batch_size: int = 10
    save_intermediate: bool = True
    verbose: bool = True
    
    @classmethod
    def from_json(cls, json_path: Path) -> "BenchmarkConfig":
        with open(json_path, 'r') as f:
            config_dict = json.load(f)
        
        if 'data_dir' in config_dict:
            config_dict['data_dir'] = Path(config_dict['data_dir'])
        if 'results_dir' in config_dict:
            config_dict['results_dir'] = Path(config_dict['results_dir'])
        if 'ground_truth_file' in config_dict:
            config_dict['ground_truth_file'] = Path(config_dict['ground_truth_file'])
        
        return cls(**config_dict)
    
    def to_json(self, json_path: Path):
        config_dict = {
            'data_dir': str(self.data_dir),
            'results_dir': str(self.results_dir),
            'ground_truth_file': str(self.ground_truth_file) if self.ground_truth_file else None,
            'providers': self.providers,
            'provider_configs': self.provider_configs,
            'metric_config': self.metric_config,
            'preprocessing': self.preprocessing,
            'batch_size': self.batch_size,
            'save_intermediate': self.save_intermediate,
            'verbose': self.verbose
        }
        
        with open(json_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
    
    def validate(self) -> List[str]:
        errors = []
        
        if not self.data_dir.exists():
            errors.append(f"Data directory does not exist: {self.data_dir}")
        
        if self.ground_truth_file and not self.ground_truth_file.exists():
            errors.append(f"Ground truth file does not exist: {self.ground_truth_file}")
        
        if not self.providers:
            errors.append("No providers specified")
        
        return errors


class ConfigManager:
    
    def __init__(self, env_file: Optional[Path] = None):
        if env_file and env_file.exists():
            load_dotenv(env_file)
        else:
            load_dotenv()
        
        self.api_keys = {
            "openai": os.getenv("OPENAI_API_KEY"),
            "google": os.getenv("GOOGLE_APPLICATION_CREDENTIALS"),
            "elevenlabs": os.getenv("ELEVENLABS_API_KEY"),
            "azure": os.getenv("AZURE_SPEECH_KEY"),
        }
    
    def get_api_key(self, provider: str) -> Optional[str]:
        return self.api_keys.get(provider.lower())
    
    def get_provider_config(self, provider: str, additional_config: Dict[str, Any] = None) -> Dict[str, Any]:
        config = {
            "api_key": self.get_api_key(provider)
        }
        
        if additional_config:
            config.update(additional_config)
        
        return config
    
    def validate_provider(self, provider: str) -> bool:
        api_key = self.get_api_key(provider)
        if not api_key:
            print(f"Warning: No API key found for {provider}")
            return False
        return True