import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Any
from datetime import datetime
from tqdm import tqdm
import traceback

from ..adapters.base import BaseASRAdapter, ASRConfig, TranscriptionResult
from ..adapters.openai import OpenAIAdapter
from ..metrics.wer import WERCalculator, WERResult
from .config import BenchmarkConfig, ConfigManager


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class BenchmarkRunner:
    
    PROVIDER_ADAPTERS = {
        "openai": OpenAIAdapter,
    }
    
    def __init__(self, config: BenchmarkConfig):
        self.config = config
        self.config_manager = ConfigManager()
        self.wer_calculator = WERCalculator(**config.metric_config)
        self.ground_truth = self._load_ground_truth()
        
        self.results = {
            "timestamp": datetime.now().isoformat(),
            "config": self._serialize_config(),
            "providers": {},
            "files": {}
        }
        
        self.config.results_dir.mkdir(parents=True, exist_ok=True)
    
    def _serialize_config(self) -> Dict[str, Any]:
        return {
            "data_dir": str(self.config.data_dir),
            "ground_truth_file": str(self.config.ground_truth_file) if self.config.ground_truth_file else None,
            "providers": self.config.providers,
            "metric_config": self.config.metric_config,
            "preprocessing": self.config.preprocessing,
        }
    
    def _load_ground_truth(self) -> Dict[str, str]:
        if not self.config.ground_truth_file:
            return {}
        
        with open(self.config.ground_truth_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        ground_truth = {}
        for doc in data.get("audio_documents", []):
            name = doc.get("name", "")
            transcription = doc.get("transcription", "")
            ground_truth[name] = transcription
        
        logger.info(f"Loaded {len(ground_truth)} ground truth transcriptions")
        return ground_truth
    
    def _get_audio_files(self) -> List[Path]:
        audio_extensions = ['.mp3', '.wav', '.mp4', '.m4a', '.flac', '.ogg']
        audio_files = []
        
        for ext in audio_extensions:
            audio_files.extend(self.config.data_dir.glob(f"*{ext}"))
        
        return sorted(audio_files)
    
    def _create_adapter(self, provider: str) -> Optional[BaseASRAdapter]:
        if provider not in self.PROVIDER_ADAPTERS:
            logger.error(f"Unknown provider: {provider}")
            return None
        
        adapter_class = self.PROVIDER_ADAPTERS[provider]
        
        provider_config = self.config.provider_configs.get(provider, {})
        api_key = self.config_manager.get_api_key(provider)
        
        if not api_key:
            logger.error(f"No API key found for {provider}")
            return None
        
        asr_config = ASRConfig(
            api_key=api_key,
            model=provider_config.get("model", "default"),
            language=provider_config.get("language", "en"),
            additional_params=provider_config.get("additional_params", {})
        )
        
        return adapter_class(asr_config)
    
    def run(self) -> Dict[str, Any]:
        audio_files = self._get_audio_files()
        
        if not audio_files:
            logger.warning(f"No audio files found in {self.config.data_dir}")
            return self.results
        
        logger.info(f"Found {len(audio_files)} audio files")
        
        for provider in self.config.providers:
            logger.info(f"\nBenchmarking provider: {provider}")
            
            adapter = self._create_adapter(provider)
            if not adapter:
                logger.error(f"Failed to create adapter for {provider}")
                continue
            
            provider_results = {
                "transcriptions": {},
                "metrics": {},
                "errors": [],
                "summary": {}
            }
            
            for audio_file in tqdm(audio_files, desc=f"Processing with {provider}"):
                try:
                    result = adapter.transcribe(audio_file)
                    
                    file_key = audio_file.stem
                    
                    provider_results["transcriptions"][file_key] = {
                        "text": result.text,
                        "processing_time": result.processing_time_seconds,
                        "metadata": result.metadata,
                        "error": result.error
                    }
                    
                    if file_key not in self.results["files"]:
                        self.results["files"][file_key] = {
                            "path": str(audio_file),
                            "ground_truth": self.ground_truth.get(file_key, ""),
                            "providers": {}
                        }
                    
                    self.results["files"][file_key]["providers"][provider] = {
                        "transcription": result.text,
                        "processing_time": result.processing_time_seconds,
                        "error": result.error
                    }
                    
                    if file_key in self.ground_truth and not result.error:
                        wer_result = self.wer_calculator.calculate(
                            self.ground_truth[file_key],
                            result.text
                        )
                        provider_results["metrics"][file_key] = wer_result.to_dict()
                        
                        self.results["files"][file_key]["providers"][provider]["wer"] = wer_result.wer
                        self.results["files"][file_key]["providers"][provider]["accuracy"] = wer_result.accuracy
                    
                    if result.error:
                        provider_results["errors"].append({
                            "file": file_key,
                            "error": result.error
                        })
                    
                    if self.config.save_intermediate:
                        self._save_intermediate_results()
                        
                except Exception as e:
                    logger.exception(f"Error processing {audio_file} with {provider}")
                    provider_results["errors"].append({
                        "file": audio_file.stem,
                        "error": str(e),
                        "traceback": traceback.format_exc()
                    })
            
            provider_results["summary"] = self._calculate_provider_summary(provider_results)
            self.results["providers"][provider] = provider_results
        
        self.results["overall_summary"] = self._calculate_overall_summary()
        
        self._save_final_results()
        
        return self.results
    
    def _calculate_provider_summary(self, provider_results: Dict[str, Any]) -> Dict[str, Any]:
        metrics = provider_results.get("metrics", {})
        
        if not metrics:
            return {
                "total_files": len(provider_results.get("transcriptions", {})),
                "successful": len(provider_results.get("transcriptions", {})) - len(provider_results.get("errors", [])),
                "failed": len(provider_results.get("errors", [])),
            }
        
        wer_values = [m["wer"] for m in metrics.values()]
        accuracy_values = [m["accuracy"] for m in metrics.values()]
        
        return {
            "total_files": len(provider_results.get("transcriptions", {})),
            "successful": len(provider_results.get("transcriptions", {})) - len(provider_results.get("errors", [])),
            "failed": len(provider_results.get("errors", [])),
            "evaluated_files": len(metrics),
            "average_wer": sum(wer_values) / len(wer_values) if wer_values else 0,
            "average_accuracy": sum(accuracy_values) / len(accuracy_values) if accuracy_values else 0,
            "min_wer": min(wer_values) if wer_values else 0,
            "max_wer": max(wer_values) if wer_values else 0,
        }
    
    def _calculate_overall_summary(self) -> Dict[str, Any]:
        summary = {
            "total_files": len(self.results["files"]),
            "total_providers": len(self.results["providers"]),
            "providers": {}
        }
        
        for provider, data in self.results["providers"].items():
            summary["providers"][provider] = data.get("summary", {})
        
        return summary
    
    def _save_intermediate_results(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        intermediate_path = self.config.results_dir / f"intermediate_{timestamp}.json"
        
        with open(intermediate_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
    
    def _save_final_results(self):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        full_results_path = self.config.results_dir / f"benchmark_results_{timestamp}.json"
        with open(full_results_path, 'w', encoding='utf-8') as f:
            json.dump(self.results, f, indent=2, ensure_ascii=False)
        
        summary_path = self.config.results_dir / f"benchmark_summary_{timestamp}.json"
        summary = {
            "timestamp": self.results["timestamp"],
            "config": self.results["config"],
            "overall_summary": self.results["overall_summary"]
        }
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {full_results_path}")
        logger.info(f"Summary saved to {summary_path}")