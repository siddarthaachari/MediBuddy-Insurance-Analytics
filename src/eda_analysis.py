from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from data_preprocessing import load_and_merge, ROOT

def run_eda():
    df = load_and_merge()
    out = ROOT / "outputs"
    charts = out / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    summary = {
        "records": int(len(df)),
        "average_charge": float(df.charges.mean()),
        "median_charge": float(df.charges.median()),
        "min_charge": float(df.charges.min()),
        "max_charge": float(df.charges.max()),
        "missing_values": int(df.isna().sum().sum()),
        "duplicate_policy_ids": int(df.policy_no.duplicated().sum())
    }
    pd.DataFrame([summary]).to_csv(out / "overall_summary.csv", index=False)
    for col in ["sex", "smoker", "region", "children"]:
        df.groupby(col).charges.agg(["count", "mean", "median", "std"]).to_csv(out / f"charges_by_{col}.csv")
    df["bmi_group"] = pd.cut(
        df.bmi, [0,18.5,25,30,35,float("inf")],
        labels=["Underweight","Normal","Overweight","Obesity I","Obesity II+"], right=False
    )
    df["age_group"] = pd.cut(
        df.age, [17,25,35,45,55,65],
        labels=["18-25","26-35","36-45","46-55","56-64"]
    )
    for col in ["bmi_group", "age_group"]:
        df.groupby(col, observed=True).charges.agg(["count","mean","median"]).to_csv(out / f"charges_by_{col}.csv")
    df[["age","bmi","children","charges"]].corr().to_csv(out / "correlations.csv")

    # Matplotlib-native charts keep the project portable across plotting-library versions.
    fig, ax = plt.subplots(figsize=(8,5))
    ax.hist(df.charges, bins=30, edgecolor="black")
    ax.set(title="Distribution of insurance charges", xlabel="Charges", ylabel="Frequency")
    fig.tight_layout(); fig.savefig(charts / "01_charges_distribution.png", dpi=160); plt.close(fig)

    box_specs = [
        ("sex", "02_charges_by_sex.png", "Charges by sex"),
        ("smoker", "03_charges_by_smoker.png", "Charges by smoking status"),
        ("region", "04_charges_by_region.png", "Charges by region"),
        ("children", "05_charges_by_children.png", "Charges by number of children")
    ]
    for col, filename, title in box_specs:
        fig, ax = plt.subplots(figsize=(8,5))
        groups = [(str(k), g.charges.dropna().values) for k,g in df.groupby(col)]
        ax.boxplot([v for _,v in groups], labels=[k for k,_ in groups])
        ax.set(title=title, xlabel=col.title(), ylabel="Charges")
        fig.tight_layout(); fig.savefig(charts / filename, dpi=160); plt.close(fig)

    for xcol, filename, title in [("age","06_age_vs_charges.png","Age vs charges"),("bmi","07_bmi_vs_charges.png","BMI vs charges")]:
        fig, ax = plt.subplots(figsize=(8,5))
        for smoker, group in df.groupby("smoker"):
            ax.scatter(group[xcol], group.charges, alpha=0.55, label=smoker)
        ax.set(title=title, xlabel=xcol.upper(), ylabel="Charges"); ax.legend(title="Smoker")
        fig.tight_layout(); fig.savefig(charts / filename, dpi=160); plt.close(fig)

    corr = df[["age","bmi","children","charges"]].corr()
    fig, ax = plt.subplots(figsize=(7,5))
    image = ax.imshow(corr.values, aspect="auto", vmin=-1, vmax=1)
    ax.set_xticks(range(len(corr.columns)), corr.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(corr.index)), corr.index)
    for i in range(len(corr.index)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i,j]:.2f}", ha="center", va="center")
    ax.set_title("Numeric feature correlation")
    fig.colorbar(image, ax=ax); fig.tight_layout(); fig.savefig(charts / "08_correlation_heatmap.png", dpi=160); plt.close(fig)
    print(summary)
    print("Charts and tables saved under outputs/")
    return df

if __name__ == "__main__":
    run_eda()
