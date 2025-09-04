#!/usr/bin/env python3

import argparse
from pathlib import Path
import json
import sys

from asr_benchmark.runner.config import BenchmarkConfig
from asr_benchmark.runner.benchmark import BenchmarkRunner
from asr_benchmark.analysis.compare import ResultsAnalyzer


def create_sample_config(output_path: Path):
    sample_config = {
        "data_dir": "data",
        "results_dir": "asr_benchmark/results",
        "ground_truth_file": "audio_transcriptions.json",
        "providers": ["openai"],
        "provider_configs": {
            "openai": {
                "model": "whisper-1",
                "language": "uk",
                "additional_params": {}
            }
        },
        "metric_config": {
            "normalize": True,
            "words_to_filter": []
        },
        "batch_size": 10,
        "save_intermediate": True,
        "verbose": True
    }
    
    with open(output_path, 'w') as f:
        json.dump(sample_config, f, indent=2)
    
    print(f"Sample configuration created at {output_path}")


def main():
    parser = argparse.ArgumentParser(description="ASR Benchmark Runner")
    parser.add_argument(
        "--config",
        type=Path,
        help="Path to benchmark configuration JSON file"
    )
    parser.add_argument(
        "--create-config",
        type=Path,
        help="Create a sample configuration file at the specified path"
    )
    parser.add_argument(
        "--analyze",
        type=Path,
        help="Analyze existing benchmark results"
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        help="Show detailed comparison when analyzing"
    )
    parser.add_argument(
        "--plot",
        type=Path,
        help="Save comparison plot to specified path"
    )
    parser.add_argument(
        "--export-csv",
        type=Path,
        help="Export comparison to CSV file"
    )
    
    args = parser.parse_args()
    
    if args.create_config:
        create_sample_config(args.create_config)
        return
    
    if args.analyze:
        analyzer = ResultsAnalyzer(args.analyze)
        analyzer.print_summary()
        
        if args.compare:
            analyzer.print_detailed_comparison()
        
        if args.plot:
            analyzer.plot_wer_comparison(args.plot)
        
        if args.export_csv:
            analyzer.export_to_csv(args.export_csv)
        
        best = analyzer.find_best_provider()
        if best:
            print(f"\n🏆 Best provider by accuracy: {best.get('best_by_accuracy', 'N/A')}")
            print(f"⚡ Fastest provider: {best.get('best_by_speed', 'N/A')}")
        
        return
    
    if not args.config:
        default_config_path = Path("benchmark_config.json")
        if default_config_path.exists():
            args.config = default_config_path
            print(f"Using default config: {default_config_path}")
        else:
            print("No configuration file specified. Creating sample config...")
            create_sample_config(Path("benchmark_config.json"))
            print("\nPlease edit benchmark_config.json and run again:")
            print("  python run_benchmark.py --config benchmark_config.json")
            return
    
    if not args.config.exists():
        print(f"Configuration file not found: {args.config}")
        sys.exit(1)
    
    config = BenchmarkConfig.from_json(args.config)
    
    errors = config.validate()
    if errors:
        print("Configuration errors:")
        for error in errors:
            print(f"  - {error}")
        sys.exit(1)
    
    print("Starting ASR benchmark...")
    runner = BenchmarkRunner(config)
    results = runner.run()
    
    print("\n✅ Benchmark complete!")
    print(f"Results saved to: {config.results_dir}")
    
    analyzer = ResultsAnalyzer()
    analyzer.results = results
    analyzer.print_summary()


if __name__ == "__main__":
    main()