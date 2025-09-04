import json
from pathlib import Path
from typing import Dict, Any, List, Optional
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from rich.console import Console
from rich.table import Table
from rich import box


class ResultsAnalyzer:
    
    def __init__(self, results_path: Optional[Path] = None):
        self.console = Console()
        self.results = None
        if results_path:
            self.load_results(results_path)
    
    def load_results(self, results_path: Path):
        with open(results_path, 'r', encoding='utf-8') as f:
            self.results = json.load(f)
        self.console.print(f"[green]Loaded results from {results_path}[/green]")
    
    def print_summary(self):
        if not self.results:
            self.console.print("[red]No results loaded[/red]")
            return
        
        summary = self.results.get("overall_summary", {})
        
        self.console.print("\n[bold cyan]Benchmark Summary[/bold cyan]")
        self.console.print(f"Timestamp: {self.results.get('timestamp', 'N/A')}")
        self.console.print(f"Total Files: {summary.get('total_files', 0)}")
        self.console.print(f"Total Providers: {summary.get('total_providers', 0)}")
        
        table = Table(title="Provider Performance", box=box.ROUNDED)
        table.add_column("Provider", style="cyan")
        table.add_column("Files", justify="right")
        table.add_column("Success", justify="right", style="green")
        table.add_column("Failed", justify="right", style="red")
        table.add_column("Avg WER", justify="right")
        table.add_column("Avg Accuracy", justify="right")
        table.add_column("Min WER", justify="right")
        table.add_column("Max WER", justify="right")
        
        for provider, stats in summary.get("providers", {}).items():
            table.add_row(
                provider,
                str(stats.get("total_files", 0)),
                str(stats.get("successful", 0)),
                str(stats.get("failed", 0)),
                f"{stats.get('average_wer', 0):.3f}" if "average_wer" in stats else "N/A",
                f"{stats.get('average_accuracy', 0):.3f}" if "average_accuracy" in stats else "N/A",
                f"{stats.get('min_wer', 0):.3f}" if "min_wer" in stats else "N/A",
                f"{stats.get('max_wer', 0):.3f}" if "max_wer" in stats else "N/A"
            )
        
        self.console.print(table)
    
    def compare_providers(self) -> pd.DataFrame:
        if not self.results:
            return pd.DataFrame()
        
        comparison_data = []
        
        for file_key, file_data in self.results.get("files", {}).items():
            for provider, provider_data in file_data.get("providers", {}).items():
                comparison_data.append({
                    "file": file_key,
                    "provider": provider,
                    "transcription": provider_data.get("transcription", ""),
                    "ground_truth": file_data.get("ground_truth", ""),
                    "wer": provider_data.get("wer", None),
                    "accuracy": provider_data.get("accuracy", None),
                    "processing_time": provider_data.get("processing_time", None),
                    "error": provider_data.get("error", None)
                })
        
        return pd.DataFrame(comparison_data)
    
    def print_detailed_comparison(self, file_filter: Optional[str] = None):
        if not self.results:
            self.console.print("[red]No results loaded[/red]")
            return
        
        for file_key, file_data in self.results.get("files", {}).items():
            if file_filter and file_filter not in file_key:
                continue
            
            self.console.print(f"\n[bold yellow]File: {file_key}[/bold yellow]")
            self.console.print(f"[dim]Path: {file_data.get('path', 'N/A')}[/dim]")
            
            ground_truth = file_data.get("ground_truth", "")
            if ground_truth:
                self.console.print(f"[green]Ground Truth:[/green] {ground_truth}")
            
            table = Table(box=box.SIMPLE)
            table.add_column("Provider")
            table.add_column("Transcription")
            table.add_column("WER", justify="right")
            table.add_column("Accuracy", justify="right")
            table.add_column("Time (s)", justify="right")
            
            for provider, provider_data in file_data.get("providers", {}).items():
                if provider_data.get("error"):
                    table.add_row(
                        provider,
                        f"[red]ERROR: {provider_data['error']}[/red]",
                        "-", "-", "-"
                    )
                else:
                    table.add_row(
                        provider,
                        provider_data.get("transcription", ""),
                        f"{provider_data.get('wer', 0):.3f}" if "wer" in provider_data else "N/A",
                        f"{provider_data.get('accuracy', 0):.3f}" if "accuracy" in provider_data else "N/A",
                        f"{provider_data.get('processing_time', 0):.2f}" if provider_data.get('processing_time') else "N/A"
                    )
            
            self.console.print(table)
    
    def plot_wer_comparison(self, save_path: Optional[Path] = None):
        if not self.results:
            return
        
        df = self.compare_providers()
        df_clean = df[df['wer'].notna()]
        
        if df_clean.empty:
            self.console.print("[yellow]No WER data available for plotting[/yellow]")
            return
        
        plt.figure(figsize=(12, 6))
        
        plt.subplot(1, 2, 1)
        sns.boxplot(data=df_clean, x='provider', y='wer')
        plt.title('WER Distribution by Provider')
        plt.xlabel('Provider')
        plt.ylabel('Word Error Rate')
        plt.xticks(rotation=45)
        
        plt.subplot(1, 2, 2)
        provider_means = df_clean.groupby('provider')['wer'].mean().sort_values()
        plt.bar(range(len(provider_means)), provider_means.values)
        plt.xticks(range(len(provider_means)), provider_means.index, rotation=45)
        plt.title('Average WER by Provider')
        plt.xlabel('Provider')
        plt.ylabel('Average WER')
        
        for i, v in enumerate(provider_means.values):
            plt.text(i, v + 0.01, f'{v:.3f}', ha='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            self.console.print(f"[green]Plot saved to {save_path}[/green]")
        else:
            plt.show()
    
    def export_to_csv(self, output_path: Path):
        df = self.compare_providers()
        df.to_csv(output_path, index=False)
        self.console.print(f"[green]Comparison exported to {output_path}[/green]")
    
    def find_best_provider(self) -> Dict[str, Any]:
        if not self.results:
            return {}
        
        df = self.compare_providers()
        df_clean = df[df['wer'].notna()]
        
        if df_clean.empty:
            return {}
        
        best_by_wer = df_clean.groupby('provider')['wer'].mean().idxmin()
        best_by_speed = df_clean.groupby('provider')['processing_time'].mean().idxmin()
        
        provider_stats = {}
        for provider in df_clean['provider'].unique():
            provider_data = df_clean[df_clean['provider'] == provider]
            provider_stats[provider] = {
                'avg_wer': provider_data['wer'].mean(),
                'avg_accuracy': provider_data['accuracy'].mean() if 'accuracy' in provider_data else None,
                'avg_processing_time': provider_data['processing_time'].mean(),
                'total_files': len(provider_data),
                'failed_files': len(df[(df['provider'] == provider) & df['error'].notna()])
            }
        
        return {
            'best_by_accuracy': best_by_wer,
            'best_by_speed': best_by_speed,
            'provider_stats': provider_stats
        }