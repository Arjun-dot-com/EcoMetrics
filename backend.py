import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def recency(df):
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df_recency = df.groupby(by='CustomerID', as_index=False)['InvoiceDate'].max()
    df_recency.columns = ['CustomerID', 'LastPurchaseDate']
    recent_date = df_recency['LastPurchaseDate'].max()
    df_recency['Recency'] = df_recency['LastPurchaseDate'].apply(lambda x: (recent_date - x).days)
    return df_recency

def frequency(df):
    # Counts unique invoice numbers per customer
    frequency_df = df.groupby('CustomerID', as_index=False)['InvoiceNo'].nunique()
    frequency_df.columns = ['CustomerID', 'Frequency']
    return frequency_df

def monetary(df):
    monetary_df = df.groupby(by='CustomerID', as_index=False)['Total Price'].sum()
    monetary_df.columns = ['CustomerID', 'Monetary']
    return monetary_df

def data_info(data):
    """inspect shape, dtypes, and null distribution across all columns"""
    print(data.shape)
    print_gap()
    print(data.dtypes)
    print_gap()
    print(data.isnull().sum())

def clean_data(data):
    # removing cancelled orders (InvoiceNo starting with 'C')
    data = data[data['InvoiceNo'].astype(str).str[0] != 'C'].copy()
    data = data[(data['Quantity'] > 0) & (data['UnitPrice'] > 0)]

    # handle missing CustomerID using Pandas dropna()
    data.dropna(subset=['CustomerID'], inplace=True)

    # Vectorized Pandas string operations: clean and standardize Description field (strip, upper, remove special characters)
    data['Description'] = (
    data['Description']
    .str.strip()
    .str.upper()
    .str.replace(r'[^A-Z0-9\s]+', '', regex=True) # Removes everything except alphanumeric and spaces
    )
    data.head()

    return data

def total_price(data):
    """Compute TotalPrice per transaction row using NumPy broadcasting: Quantity × UnitPrice"""
    quantity = np.array(data["Quantity"])
    unit_price = np.array(data["UnitPrice"])
    total_price = quantity * unit_price
    data['Total Price'] = total_price
    return data

def rfm_calc(data):

    # Merging RFM Values
    data_rec = recency(data)
    data_fre = frequency(data)
    data_mon = monetary(data)

    rf = data_rec.merge(data_fre, on="CustomerID")
    rfm = rf.merge(data_mon, on="CustomerID").drop(columns='LastPurchaseDate')
    
    # Ranking Customers based on RFM
    rfm["R Rank"] = rfm["Recency"].rank(ascending=False)
    rfm["F Rank"] = rfm['Frequency'].rank(ascending=True)
    rfm["M Rank"] = rfm['Monetary'].rank(ascending=True)

    # Normalizing Ranks
    rfm['R_rank_norm'] = (rfm['R Rank'] / rfm['R Rank'].max()) * 100
    rfm['F_rank_norm'] = (rfm['F Rank'] / rfm['F Rank'].max()) * 100
    rfm['M_rank_norm'] = (rfm['M Rank'] / rfm['M Rank'].max()) * 100
    
    rfm.drop(columns=['R Rank', 'F Rank','M Rank'], inplace=True)

    rfm['RFM Score'] = 0.15 * rfm['R_rank_norm'] + 0.28 * rfm['F_rank_norm'] + 0.57 * rfm['M_rank_norm']
    rfm['RFM Score'] *= 0.05
    rfm = rfm.round(2)

    rfm["Customer_segment"] = np.where(rfm['RFM Score'] > 4.5, "Top Customers",
                                       np.where(rfm['RFM Score'] > 4, "High value Customer",
                                                np.where(rfm['RFM Score'] > 3, "Medium Value Customer",
                                                         np.where(rfm['RFM Score'] > 1.6, 'Low Value Customers', 'Lost Customers'))))

    # Merge customer RFM table with country metadata using Pandas join()
    # Get the most frequent country for each customer
    customer_country = data.groupby('CustomerID')['Country'].agg(lambda x: x.mode()[0]).reset_index()
    
    # Merge country metadata into the customer-level RFM table
    rfm = pd.merge(rfm, customer_country, on="CustomerID", how='left')
    
    return data, rfm

def scatter_plot(rfm):
    """Scatter plot: Frequency vs Monetary value (point size proportional to Recency score)"""

    plt.figure(figsize=(10, 8))
    # Add 1 to avoid division by zero
    sizes = (1 / (rfm['Recency'] + 1)) * 5000 
    plt.scatter(rfm['Frequency'], rfm['Monetary'], s=sizes, alpha=0.5, c=rfm['Recency'], cmap='coolwarm')
    plt.title('RFM Analysis: Frequency vs Monetary (Size = Recency)')
    plt.xlabel('Frequency (Number of Orders)')
    plt.ylabel('Monetary Value (Total Spent)')
    plt.colorbar(label='Recency Score (Higher = More Recent)')
    return plt.gcf()

def histo_plot(data, rfm):
    """Histogram: distribution of customer order values and customer lifetime spend (log scale)"""

    order_values = data[data['Total Price'] > 0]['Total Price']
    lifetime_spend = rfm[rfm['Monetary'] > 0]['Monetary']
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    bins_order = np.logspace(np.log10(order_values.min()), np.log10(order_values.max()), 50)
    axes[0].hist(order_values, bins=bins_order, color='#4C72B0', edgecolor='black')
    axes[0].set_xscale('log') 
    axes[0].set_yscale('log')
    axes[0].set_title('Distribution of Customer Order Values', fontsize=14, pad=10)
    axes[0].set_xlabel('Order Value ($) - Log Scale', fontsize=12)
    axes[0].set_ylabel('Frequency - Log Scale', fontsize=12)
    axes[0].grid(axis='y', alpha=0.3)

    bins_spend = np.logspace(np.log10(lifetime_spend.min()), np.log10(lifetime_spend.max()), 50)
    axes[1].hist(lifetime_spend, bins=bins_spend, color='#55A868', edgecolor='black')
    axes[1].set_xscale('log')
    axes[1].set_yscale('log')
    axes[1].set_title('Distribution of Customer Lifetime Spend', fontsize=14, pad=10)
    axes[1].set_xlabel('Lifetime Spend ($) - Log Scale', fontsize=12)
    axes[1].set_ylabel('Frequency - Log Scale', fontsize=12)
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    return plt.gcf()

def vip_cust(data, rfm):
    """NumPy fancy indexing: extract top 5% VIP customers by Monetary value and profile their purchasing behavior"""

    customer_ids_np = rfm['CustomerID'].to_numpy()
    monetary_np = rfm['Monetary'].to_numpy()
    threshold_95 = np.percentile(monetary_np, 95)
    vip_mask = monetary_np >= threshold_95
    vip_customer_ids = customer_ids_np[vip_mask]

    print(f"Threshold for Top 5% VIPs: ${threshold_95:,.2f}")
    print(f"Number of VIP Customers isolated: {len(vip_customer_ids)}")
    print("-" * 40)

    vip_data = data[data['CustomerID'].isin(vip_customer_ids)]

    total_revenue = data['Total Price'].sum()
    vip_revenue = vip_data['Total Price'].sum()

    print("VIP CUSTOMER PROFILE")
    print(f"VIPs generate {(vip_revenue/total_revenue)*100:.1f}% of total revenue")
    print(f"Average Order Size: ${vip_data['Total Price'].mean():,.2f} per item line")

    print("\nTop 5 Products Bought by VIPs (by Quantity):")
    top_vip_products = (vip_data.groupby('Description')['Quantity'].sum().sort_values(ascending=False).head(5))
    return top_vip_products

def pivot_table(data):
    """Pivot table: total revenue by Country and top-level product category (first word of Description)"""
    data['ProductCategory'] = data['Description'].astype(str).str.split().str[0]
    piv = data.pivot_table(index='Country', columns='ProductCategory', values='Total Price', aggfunc='sum', fill_value=0)
    return piv

def print_gap():
    print()
    print(40 * "-")
    print()

def print_head(data, str1):
    print_gap()
    if str1.lower() == "head":
        print(data.head())
    elif str1.lower() == "info":
        print(data.info())
    else:
        print("Invalid string")

if __name__ == "__main__":
    df = pd.read_csv(r"resources/data.csv", encoding="latin1")
    print("Data Read!")

    print_head(data=df, str1="info")
    data_info(df)
    
    df = clean_data(df)
    print_head(df, "head")
    
    df = total_price(df)
    print_head(df, "info")
    
    df, rfm = rfm_calc(df)
    print_head(df, "head")
    print_head(rfm, "info")

    pivot = pivot_table(df)
    print_head(pivot, "head")

    scatter_plot(rfm=rfm)
    histo_plot(df, rfm)

    vip_info = vip_cust(df, rfm)
    print_head(vip_info, "head")