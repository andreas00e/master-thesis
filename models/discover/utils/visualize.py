import numpy as np
import pandas as pd
import seaborn as sns
from omegaconf import DictConfig
from sklearn.manifold import TSNE
from matplotlib.lines import Line2D
import matplotlib.colors as mcolors
from matplotlib import pyplot as plt
   
from torchtyping import TensorType


TASK_DICT = {
    0: "square",
    1: "threading"
}

ROBOT_DICT = {
    0: "iiwa", 
    1: "panda",
    2: "sawyer", 
    3: "ur5e"
}

TASK_EDGE_COLORS = {
    "square": "black",
    "threading": "cyan"
}

ROBOT_MARKERS = {
    "iiwa": "o",
    "panda": "s",
    "sawyer": "^",
    "ur5e": "D"
}


class Visualize(): 
    def __init__(
        self, 
        tsne_kwargs: DictConfig
        ) -> None: 
        
        self.tsne_kwargs = tsne_kwargs
        self.tsne = TSNE(**self.tsne_kwargs)
           
    def plot_(
        self, 
        x: TensorType["n", "k"],
        label: TensorType["n, k"], 
        idxs: TensorType["n"],
        task: TensorType["n"], 
        robot: TensorType["n"], 
        fname: str
        ) -> None:
                                
        x = x.numpy() # [n, k]
        label_max = label.max(-1).values.numpy() # [n]
        label_idx = label.argmax(-1).numpy() # [n]
        idxs = idxs.numpy() # [n]
        task = task.numpy() # [n]
        robot = robot.numpy() # [n]
        
        unique_labels = np.unique(label_idx)
        palette = sns.color_palette("rocket", n_colors=len(unique_labels))
        color_map = dict(zip(np.unique(label_idx), palette))
        rgba_colors = np.array([mcolors.to_rgba(color_map[l]) for l in label_idx]) # assign a base RGB color to each category
        rgba_colors[:, 3] = np.clip(label_max, 0.05, 1.0) # assign opacity to each sample based on assignment confidence 
            
        x_2d = self.tsne.fit_transform(x) # [n, 2]
        
        df = pd.DataFrame({
            "x": x_2d[:, 0], 
            "y": x_2d[:, 1], 
            "idxs": idxs,  
            "label": label_idx,
            "task": pd.Series(task.astype(int)).map(TASK_DICT).fillna(pd.Series(task.astype(int)).astype(str)),
            "robot": pd.Series(robot.astype(int)).map(ROBOT_DICT).fillna(pd.Series(robot.astype(int)).astype(str))
            })

        s_min, s_max = 10, 100 # match marker size range to prior sizes=(10, 100)
        idx_span = df["idxs"].max() - df["idxs"].min()
        if idx_span > 0:
            df["marker_size"] = s_min + ((df["idxs"] - df["idxs"].min()) / idx_span) * (s_max - s_min)
        else:
            df["marker_size"] = (s_min + s_max) / 2.0

        fallback_markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
        unique_robots = df["robot"].unique()
        robot_marker_map = {
            rob: ROBOT_MARKERS.get(rob, fallback_markers[i % len(fallback_markers)])
            for i, rob in enumerate(unique_robots)
        }
         
        fig, ax = plt.subplots(figsize=(10, 6))
        for rob in unique_robots:
            rob_mask = (df["robot"] == rob).values
            sub_df = df[rob_mask]
            sub_rgba = rgba_colors[rob_mask]
            sub_edgecolors = sub_df["task"].map(TASK_EDGE_COLORS).fillna("gray").tolist()

            ax.scatter(
                sub_df["x"],
                sub_df["y"],
                c=sub_rgba,
                s=sub_df["marker_size"],
                marker=robot_marker_map[rob],
                edgecolors=sub_edgecolors,
                linewidths=1.2,
            )

        label_handles = [
            Line2D([], [], marker="o", linestyle="None", markerfacecolor=color_map[l], markeredgecolor="none", markersize=8, label=str(l))
            for l in unique_labels
        ]
        label_title = [Line2D([], [], linestyle="None", label="label")]

        task_handles = [
            Line2D([], [], marker="o", linestyle="None", markerfacecolor="none", markeredgecolor=TASK_EDGE_COLORS.get(t, "gray"), markeredgewidth=1.5, markersize=8, label=str(t))
            for t in df["task"].unique()
        ]
        task_title = [Line2D([], [], linestyle="None", label="task")]

        robot_handles = [
            Line2D([], [], marker=robot_marker_map[rob], linestyle="None", markerfacecolor="gray", markeredgecolor="none", markersize=8, label=str(rob))
            for rob in unique_robots
        ]
        robot_title = [Line2D([], [], linestyle="None", label="robot")]

        all_handles = label_title + label_handles + task_title + task_handles + robot_title + robot_handles
        all_labels = [h.get_label() for h in all_handles]

        ax.legend(
            handles=all_handles,
            labels=all_labels,
            loc="upper left",
            bbox_to_anchor=(1.02, 1),
            ncol=2,
            frameon=True,
        )

        fig.savefig(fname, bbox_inches="tight")
        plt.close(fig)