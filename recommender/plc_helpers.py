"""Analysis helpers retained from the PLC project, without CLI and path configuration."""
import pandas as pd
from IPython.display import display

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
except ImportError:
    plt = sns = None

BOX_COLOR = "#8e71d4"   # Box color
MEDIAN_COLOR = "#a82cd0"  # Median line color
MEAN_COLOR = "#402673"  # Mean marker color
OUTLIER_COLOR = "#ff3d63"  # Outlier color

# 🔹 Define global Seaborn style
SEABORN_STYLE = {
    "axes.facecolor": "#f4f1fb",  # Background of plots
    "figure.facecolor": "#ffffff",  # Background of figure
    "grid.color": "white",  # Grid lines
    "grid.linestyle": "-",  # Grid line style
    "axes.edgecolor": "white",  # Border color
    "axes.labelcolor": "#402673",  # Label color
    "xtick.color": "#402673",  # X-axis ticks
    "ytick.color": "#402673",  # Y-axis ticks
    "axes.titlecolor": "#402673",  # Title color

    # 🔹 Global Boxplot Customization
    "boxplot.boxprops.color": BOX_COLOR,  # Box color
    "boxplot.medianprops.color": MEDIAN_COLOR,  # Median line color
    "boxplot.whiskerprops.color": BOX_COLOR,  # Whisker color
    "boxplot.capprops.color": BOX_COLOR,  # Cap line color
    "boxplot.flierprops.marker": "o",  # Outlier marker (valid)
    "boxplot.flierprops.markeredgecolor": OUTLIER_COLOR,  # Outlier color (valid)
    "boxplot.meanprops.marker": "o",
    "boxplot.meanprops.markerfacecolor": MEAN_COLOR,
    "boxplot.meanprops.markeredgecolor": MEAN_COLOR
}

# 🔹 Function to Apply Global Style
def set_global_style():
    """Apply global Seaborn and Matplotlib styles for all plots."""
    sns.set_theme(style="darkgrid", rc=SEABORN_STYLE)
    sns.set_palette([BOX_COLOR, MEDIAN_COLOR, MEAN_COLOR, OUTLIER_COLOR])


def histogram_boxplot(data, feature, xline=None, yline=None, figsize=(12, 7), kde=True, bins=30):
    """
    Boxplot and histogram combined with optional lines at specific X and Y values.

    data: dataframe
    feature: dataframe column
    xline: vertical line on histogram (default None)
    yline: horizontal line on boxplot (default None)
    figsize: size of figure (default (12, 7))
    kde: whether to the show density curve (default True)
    bins: number of bins for histogram (default 30)
    """
    # IQR and UpperBound
    Q1 = data[feature].quantile(0.25)
    Q3 = data[feature].quantile(0.75)
    IQR = Q3 - Q1
    UpperBound = Q3 + 1.5 * IQR

    # create subplots
    f2, (ax_box2, ax_hist2) = plt.subplots(
        nrows=2,
        sharex=True,
        gridspec_kw={"height_ratios": (0.25, 0.75)},
        figsize=figsize,
    )
    f2.suptitle(f"Histogram and Boxplot of {feature}", fontsize=16, y=0.95)

    # Boxplot
    sns.boxplot(
        data=data,
        x=feature,
        ax=ax_box2,
        linewidth=1.5,
        showmeans=True,
        boxprops=dict(edgecolor="#8e71d4", linewidth=2),
        whiskerprops=dict(color="#8e71d4", linewidth=2),
        capprops=dict(color="#8e71d4", linewidth=2),
        medianprops=dict(color="#a82cd0", linewidth=2),
        meanprops={"marker": "o", "markerfacecolor": "#402673", "markeredgecolor": "#402673"},
        flierprops=dict(markeredgecolor='#ff3d63', marker='o', markersize=6),
        color="#c6b8eb")

    # Histogram
    sns.histplot(
        data=data,
        x=feature,
        kde=kde,
        ax=ax_hist2,
        bins=bins,
        color="#8d71d4",
        edgecolor="#f4f1fb")

    # Add Mean, Median, and UpperBound lines
    ax_hist2.axvline(data[feature].mean(), color="#402673", linestyle="--", label="Mean")
    ax_hist2.axvline(data[feature].median(), color="#a82cd0", linestyle="-", label="Median")
    ax_hist2.axvline(UpperBound, color="#ff16a2", linestyle=":", label="Upper Bound")

    # Add optional X line (vertical line on histogram)
    if xline is not None:
        ax_hist2.axvline(x=xline, color="red", linestyle="--", linewidth=2, label=f"X = {xline}")

    # Add optional Y line (horizontal line on boxplot)
    if yline is not None:
        ax_box2.axhline(y=yline, color="red", linestyle="--", linewidth=2, label=f"Y = {yline}")

    # Customize grid lines
    ax_hist2.grid(color="white", linestyle="-", linewidth=1)
    ax_box2.grid(color="white", linestyle="-", linewidth=1)

    # Apply background color
    f2.patch.set_facecolor("#ffffff")
    ax_box2.set_facecolor("#f4f1fb")
    ax_hist2.set_facecolor("#f4f1fb")

    # Change border (spines) to white
    for spine in ax_box2.spines.values():
        spine.set_edgecolor("white")

    for spine in ax_hist2.spines.values():
        spine.set_edgecolor("white")

    # Add legend
    ax_hist2.legend()
    if yline is not None:
        ax_box2.legend()

    # Adjust layout
    plt.tight_layout()
    plt.show()
    plt.close('all')


def categorical_display(data, thousand_sep=",", show_percentage=True):
    """
    Displays categorical columns summary in a DataFrame format.

    Parameters:
    - data (pd.DataFrame): The DataFrame to analyze.
    - thousand_sep (str, optional): Choose ',' or '.' as thousand separator.
    - show_percentage (bool, optional): Choose whether to show percentage values.

    Returns:
    - None (prints formatted tables)
    """
    # Detect categorical columns
    cat_col = data.select_dtypes(include=['object']).columns.tolist()

    print("Categorical columns:", cat_col)
    print("Total categorical columns:", len(cat_col))
    print("=" * 80, "\n\n")

    # Configuración del formato de porcentaje según el separador de miles
    decimal_sep = "." if thousand_sep == "," else ","

    # Loop through each categorical column
    for column in cat_col:
        unique_count = data[column].nunique()
        counts = data[column].value_counts()
        percentages = (counts / counts.sum()) * 100

        # Creating DataFrame
        summary_df = pd.DataFrame({'Count': counts})

        # Formatting Count with the chosen separator
        summary_df['Count'] = summary_df['Count'].apply(lambda x: f"{x:,}" if thousand_sep == "," else f"{x:,}".replace(",", "."))

        # Adding percentage column if requested
        if show_percentage:
            summary_df['Percentage'] = percentages.map(lambda x: f"{x:,.2f}".replace(",", decimal_sep) + "%")

        # Displaying the summary
        print(f"📌 {column} ({unique_count} unique values)\n")
        display(summary_df)  # Show as a DataFrame in Jupyter Notebook
        print("-" * 80, "\n\n")


# 📌 Función 2: Summary of numerical and categorical variables
def summarize_data(df):
    """
    Generates and displays two summary tables:
    1. Categorical variables (count, unique, top, freq)
    2. Numerical variables (count, mean, std, min, 25%, 50%, 75%, max, IQR, UpperBound)

    Parameters:
    - df (pd.DataFrame): The DataFrame to analyze.

    Returns:
    - Tuple: (desc_categorical, desc_numeric) as Pandas DataFrames.
    """
    # Obtener la descripción general
    desc = df.describe(include='all').T

    # Separar numéricas y categóricas
    numeric_cols = df.select_dtypes(include=['number']).columns
    categorical_cols = df.select_dtypes(include=['object', 'category']).columns

    # Filtrar descripción para cada tipo de variable
    desc_numeric = desc.loc[numeric_cols].drop(columns=['unique', 'top', 'freq'], errors='ignore').dropna(how="all")
    desc_categorical = desc.loc[categorical_cols][['count', 'unique', 'top', 'freq']]

    # Calcular IQR y Upper Bound solo para numéricas
    Q1 = df[numeric_cols].quantile(0.25)
    Q3 = df[numeric_cols].quantile(0.75)
    IQR = Q3 - Q1
    UpperBound = Q3 + 1.5 * IQR

    # Agregar IQR y Upper Bound a la tabla de numéricas
    desc_numeric['IQR'] = IQR
    desc_numeric['UpperBound'] = UpperBound

    # Mostrar las dos tablas por separado
    print("📊 Categorical Variables Summary\n")
    display(desc_categorical)

    print("\n\n","\n\n📈 Numerical Variables Summary\n")
    display(desc_numeric)

  #  return desc_categorical, desc_numeric  # Retorna las tablas para análisis adicional si es necesario
