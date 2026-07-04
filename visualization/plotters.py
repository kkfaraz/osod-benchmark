import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from utils.logger import logger

class BenchmarkVisualizer:
    def __init__(self, output_dir: str = "outputs/figures", formats: list = ["png", "pdf", "svg"]):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.formats = formats
        
        # Set styling
        sns.set_theme(style="whitegrid")
        plt.rcParams.update({'font.size': 12, 'font.family': 'sans-serif'})

    def _save_plt(self, filename: str):
        for fmt in self.formats:
            plt.savefig(self.output_dir / f"{filename}.{fmt}", bbox_inches='tight', dpi=300)
        plt.close()

    def _save_plotly(self, fig: go.Figure, filename: str):
        for fmt in self.formats:
            try:
                if fmt == "html":
                    fig.write_html(str(self.output_dir / f"{filename}.html"))
                else:
                    fig.write_image(str(self.output_dir / f"{filename}.{fmt}"), scale=2)
            except Exception as e:
                logger.warning(f"Could not save plotly figure as {fmt}. Install kaleido if missing. Error: {e}")

    def plot_map_comparison_bar(self, data: pd.DataFrame):
        """
        Plots a bar chart comparing mAP across models.
        Expected data format: DataFrame with columns ['Model', 'mAP', 'Type']
        """
        plt.figure(figsize=(10, 6))
        sns.barplot(data=data, x='Model', y='mAP', hue='Type', dodge=False, palette='viridis')
        plt.title('Mean Average Precision (mAP) Comparison')
        plt.ylabel('mAP')
        plt.xticks(rotation=45, ha='right')
        plt.legend(title='Paradigm', bbox_to_anchor=(1.05, 1), loc='upper left')
        self._save_plt("map_comparison_bar")

    def plot_inference_time_vs_map(self, data: pd.DataFrame):
        """
        Plots a bubble chart (scatter) for Inference Time vs mAP.
        Expected data format: DataFrame with columns ['Model', 'mAP', 'FPS', 'Type', 'Parameters (M)']
        """
        fig = px.scatter(
            data, x='FPS', y='mAP', size='Parameters (M)', color='Type', 
            hover_name='Model', log_x=True, size_max=40,
            title='Performance vs Efficiency (Bubble size = Model Parameters)',
            labels={'FPS': 'Frames Per Second (Log Scale)', 'mAP': 'mAP'}
        )
        self._save_plotly(fig, "fps_vs_map_bubble")

    def plot_radar_chart(self, data: pd.DataFrame):
        """
        Plots a radar/spider chart for multi-dimensional comparison.
        Expected data format: DataFrame where index is Model names, and columns are metrics 
        (e.g. Known mAP, Novel mAP, Seg Quality, FPS, Parameter Efficiency). Values should be normalized 0-1.
        """
        categories = data.columns.tolist()
        
        fig = go.Figure()
        
        for index, row in data.iterrows():
            fig.add_trace(go.Scatterpolar(
                r=row.values.tolist() + [row.values[0]], # Close the loop
                theta=categories + [categories[0]],
                fill='toself',
                name=index
            ))
            
        fig.update_layout(
            polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
            showlegend=True,
            title="Multidimensional Architecture Comparison"
        )
        self._save_plotly(fig, "multidimensional_radar")

    def plot_known_vs_novel_heatmap(self, data: pd.DataFrame):
        """
        Plots a heatmap showing performance degradation from Known to Novel categories.
        Expected data format: DataFrame indexed by Model, columns ['Known mAP', 'Novel mAP']
        """
        plt.figure(figsize=(8, 6))
        sns.heatmap(data, annot=True, cmap='YlGnBu', fmt='.1f')
        plt.title('Known vs Novel Category Generalization (mAP)')
        self._save_plt("known_vs_novel_heatmap")
