"""
第13回 例題：生徒の成績データのクラスタリング【虫食いバージョン】
- スライドを見ながら、「____」の部分を埋めて完成させよう
- 完成したら実行し、3 枚のグラフ (dendro.png / scree.png / pca_cluster.png) を確認する

【日本語表示のための下準備（初回だけ）】
    pip install matplotlib-fontja
"""
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib_fontja  # noqa: F401
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

CUD = sns.color_palette("colorblind")
sns.set_theme(style="whitegrid", palette="colorblind",
              rc={"font.family": plt.rcParams["font.family"],
                  "axes.unicode_minus": False, "font.size": 12})


# 1. データを読み込む -----------------------------------------------------
df = pd.read_csv("scores.csv").set_index("student")
print("=== データ先頭 5 行 ===")
print(df.head())


# 2. 標準化：変数のスケールをそろえる -------------------------------------
# ヒント：スライド P8「なぜ標準化するか」／`StandardScaler`
Xs = StandardScaler().fit_transform(df)   # TODO(1): 標準化


# 3. デンドログラム（ウォード法） ----------------------------------------
# ヒント：スライド P7「ウォード法の考え方」／method 名は英語で
Z = linkage(Xs, method="ward")   # TODO(2): 統合基準

fig, ax = plt.subplots(figsize=(9, 4.5))
dendrogram(Z, labels=df.index.astype(str).tolist(),
           color_threshold=0, above_threshold_color="#666666", ax=ax)
ax.axhline(5.0, color=CUD[1], linestyle="--", linewidth=2, label="切ると 2グループ")
ax.axhline(2.5, color=CUD[0], linestyle="-.", linewidth=2, label="切ると 4グループ")
ax.set_title("デンドログラム（ウォード法・標準化後）")
ax.set_xlabel("生徒 No.")
ax.set_ylabel("距離")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=13, frameon=False)
fig.tight_layout()
fig.savefig("dendro.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("saved: dendro.png")


# 4. ウォード法でクラスタリング -------------------------------------------
# ヒント：スライド P8／教科書の例題と同じ「4グループ」に分ける
labels = AgglomerativeClustering(
    n_clusters=4, linkage="ward"  # TODO(3): グループ数 / 統合基準
).fit_predict(Xs)

print("=== cluster labels (k=4) ===")
for no, lb in zip(df.index, labels):
    print(f"  student {no}: cluster {lb + 1}")


# 5. PCA で 2 次元に落として、寄与率を確認 -------------------------------
# ヒント：スライド P10「PCAの考え方」／P11「寄与率」
pca = PCA()                    # TODO(4): PCA を作る
Z2 = pca.fit_transform(Xs)      # 標準化データを主成分に変換
ev = pca.explained_variance_ratio_                   # TODO(5): 各主成分の寄与率
cum = ev.cumsum()               # 累積寄与率
print("=== 寄与率 ===")
print("each:  ", [f"{r:.1%}" for r in ev])
print("cumsum:", [f"{r:.1%}" for r in cum])


# 6. スクリープロット（寄与率と累積寄与率） -----------------------------
scree = pd.DataFrame({
    "PC":  [f"PC{i}" for i in range(1, len(ev) + 1)],
    "ev":  ev,
    "cum": cum,
})
fig, ax = plt.subplots(figsize=(6.5, 4))
sns.barplot(data=scree, x="PC", y="ev", color=CUD[0], label="寄与率", ax=ax)
ax.plot(range(len(ev)), cum, color=CUD[1], marker="o", linewidth=2, label="累積寄与率")
for i, y in enumerate(cum):
    ax.annotate(f"{y:.0%}", (i, y), textcoords="offset points",
                xytext=(0, 8), ha="center", fontsize=11)
ax.set_ylabel("寄与率")
ax.set_xlabel("")
ax.set_title("主成分ごとの寄与率・累積寄与率")
ax.set_ylim(0, 1.15)
ax.legend(loc="center right")
fig.tight_layout()
fig.savefig("scree.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("saved: scree.png")


# 7. PC1-PC2 平面にクラスタを描く -----------------------------------------
plot_df = pd.DataFrame({
    "PC1": Z2[:, 0],
    "PC2": Z2[:, 1],
    "cluster": [f"クラスタ{lb + 1}" for lb in labels],
    "student": df.index.astype(str),
})
hue_order = [f"クラスタ{i}" for i in range(1, 5)]
fig, ax = plt.subplots(figsize=(8, 5))
sns.scatterplot(data=plot_df, x="PC1", y="PC2",
                hue="cluster", style="cluster",
                hue_order=hue_order, style_order=hue_order,
                markers=["o", "s", "D", "^"], s=180,
                edgecolor="white", linewidth=1.2,
                palette="colorblind", ax=ax)
for _, row in plot_df.iterrows():
    ax.annotate(row["student"], (row["PC1"], row["PC2"]),
                xytext=(7, 5), textcoords="offset points", fontsize=11)
ax.axhline(0, color="#bbb", linewidth=0.8, zorder=0)
ax.axvline(0, color="#bbb", linewidth=0.8, zorder=0)
ax.set_xlabel(f"PC1 ({ev[0]:.1%})")
ax.set_ylabel(f"PC2 ({ev[1]:.1%})")
ax.set_title(f"PC1-PC2 平面上のクラスタ（累積寄与率 {cum[1]:.1%}）")
ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1.0), frameon=False, fontsize=13)
fig.tight_layout()
fig.savefig("pca_cluster.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("saved: pca_cluster.png")
