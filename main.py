from flask import Flask, render_template
import io
import base64
import matplotlib
matplotlib.use('Agg') # Forces matplotlib to not open windows (crucial for web servers)

# Import your custom functions
from backend import clean_data, total_price, rfm_calc, scatter_plot, histo_plot, vip_cust, pivot_table
import pandas as pd

app = Flask(__name__)

# --- GLOBAL DATA LOADING ---
# We load and process the data once here so the web pages load instantly.
print("Loading and processing dataset for Web Server...")
raw_df = pd.read_csv("resources/data.csv", encoding="latin1")
df_cleaned = clean_data(raw_df)
df_priced = total_price(df_cleaned)
df_final, rfm_table = rfm_calc(df_priced)
vip_data = vip_cust(df_final, rfm_table)
pivot_data = pivot_table(df_final)
print("Data processing complete! Server ready.")

# --- HELPER FUNCTION: Plot to HTML ---
def plot_to_base64(fig):
    """Converts a matplotlib figure into an HTML-readable image string."""
    img = io.BytesIO()
    fig.savefig(img, format='png', bbox_inches='tight', transparent=True)
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode('utf8')
    fig.clf() # Clear memory
    return f"data:image/png;base64,{plot_url}"

# --- ROUTES ---

# --- ROUTES ---

@app.route('/')
def home():
    # 1. Get Shape
    shape = raw_df.shape
    
    # 2. Replicate df.info() and null distribution into a clean dataframe
    info_df = pd.DataFrame({
        'Column Name': raw_df.columns,
        'Non-Null Count': raw_df.notnull().sum().values,
        'Null Missing': raw_df.isnull().sum().values,
        'Data Type': raw_df.dtypes.astype(str).values
    })
    info_table = info_df.to_html(classes='table table-hover', border=0, index=False)
    
    # Get raw dataset preview
    raw_table = raw_df.head(100).to_html(classes='table table-hover', border=0, index=False)
    
    # Render base.html and pass the variables into the template
    return render_template('base.html', shape=shape, info_table=info_table, raw_table=raw_table)

@app.route('/rfm')
def rfm_info():
    # Convert the processed RFM table to HTML
    rfm_html = rfm_table.head(100).to_html(classes='table table-hover', border=0, index=False)
    return render_template('rfm.html', rfm_table=rfm_html)

@app.route('/scatter')
def scatter():
    fig = scatter_plot(rfm_table)
    img_data = plot_to_base64(fig)
    return render_template('scatter.html', plot_url=img_data)

@app.route('/histogram')
def histogram():
    fig = histo_plot(df_final, rfm_table)
    img_data = plot_to_base64(fig)
    return render_template('histogram.html', plot_url=img_data)

@app.route('/vip')
def vip():
    # Convert the pandas series to a dictionary for easy HTML rendering
    top_products = vip_data.to_dict()
    return render_template('vip.html', products=top_products)

@app.route('/pivot')
def pivot():
    # Convert the pivot table directly into an HTML table with bootstrap classes
    pivot_html = pivot_data.head(15).to_html(classes='table table-hover', border=0)
    return render_template('pivot.html', table=pivot_html)

if __name__ == '__main__':
    app.run(debug=True)