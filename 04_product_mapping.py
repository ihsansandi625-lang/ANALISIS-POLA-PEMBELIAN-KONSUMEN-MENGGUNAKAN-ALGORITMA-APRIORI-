
import pandas as pd

# ==========================================
# 1. MEMBACA DATA CLEANED
# ==========================================
file_path = "dataset/Online_Retail_Cleaned.xlsx"

df = pd.read_excel(file_path)

# ==========================================
# 2. MEMBUAT PEMETAAN KODE PRODUK
# ==========================================
product_map = (
    df.groupby("StockCode")["Description"]
    .agg(lambda x: x.mode().iloc[0] if not x.mode().empty else x.iloc[0])
    .reset_index()
)

product_map.columns = ["StockCode", "Description"]

# ==========================================
# 3. MENAMPILKAN PRODUK TERATAS
# ==========================================
top_codes = [
    "85123A", "85099B", "22423", "47566", "20725",
    "84879", "22197", "22720", "21212", "22383",
    "22916", "22917", "22918", "22920"
]

top_products = product_map[
    product_map["StockCode"].astype(str).isin(top_codes)
]

print("=" * 60)
print("PEMETAAN KODE PRODUK")
print("=" * 60)

print(top_products.to_string(index=False))

# ==========================================
# 4. MENYIMPAN HASIL PEMETAAN
# ==========================================
product_map.to_csv(
    "dataset/Product_Description_Map.csv",
    index=False
)

print("\nFile pemetaan berhasil disimpan:")
print("dataset/Product_Description_Map.csv")
print("\nJumlah kode produk:", len(product_map))
