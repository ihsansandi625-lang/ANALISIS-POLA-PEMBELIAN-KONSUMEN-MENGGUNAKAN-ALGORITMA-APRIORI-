
import pandas as pd

# ==========================================
# 1. MEMBACA DATASET ASLI
# ==========================================
file_path = "dataset/Online Retail.xlsx"
df = pd.read_excel(file_path, engine="openpyxl")

print("=" * 55)
print("PROSES DATA PREPROCESSING - ONLINE RETAIL")
print("=" * 55)

print(f"\nJumlah data awal: {len(df):,}")

# ==========================================
# 2. MENGHAPUS DATA DUPLIKAT
# ==========================================
duplicate_count = df.duplicated().sum()
df = df.drop_duplicates().copy()

print(f"\nData duplikat dihapus: {duplicate_count:,}")
print(f"Sisa data: {len(df):,}")

# ==========================================
# 3. MENGHAPUS INVOICE PEMBATALAN
# ==========================================
cancelled = df["InvoiceNo"].astype(str).str.startswith("C")
cancelled_count = cancelled.sum()

df = df.loc[~cancelled].copy()

print(f"\nInvoice pembatalan dihapus: {cancelled_count:,}")
print(f"Sisa data: {len(df):,}")

# ==========================================
# 4. MENGHAPUS QUANTITY NEGATIF ATAU NOL
# ==========================================
invalid_quantity = df["Quantity"] <= 0
invalid_quantity_count = invalid_quantity.sum()

df = df.loc[~invalid_quantity].copy()

print(f"\nQuantity negatif/nol dihapus: {invalid_quantity_count:,}")
print(f"Sisa data: {len(df):,}")

# ==========================================
# 5. MENGHAPUS UNITPRICE NEGATIF ATAU NOL
# ==========================================
invalid_price = df["UnitPrice"] <= 0
invalid_price_count = invalid_price.sum()

df = df.loc[~invalid_price].copy()

print(f"\nUnitPrice negatif/nol dihapus: {invalid_price_count:,}")
print(f"Sisa data: {len(df):,}")

# ==========================================
# 6. MENANGANI DESCRIPTION KOSONG
# ==========================================
missing_description = (
    df["Description"].isna()
    | df["Description"].astype(str).str.strip().eq("")
)
missing_description_count = missing_description.sum()

df = df.loc[~missing_description].copy()

print(f"\nDescription kosong dihapus: {missing_description_count:,}")
print(f"Sisa data: {len(df):,}")

# ==========================================
# 7. MENYIMPAN DATA HASIL PREPROCESSING
# ==========================================
output_path = "dataset/Online_Retail_Cleaned.xlsx"
df.to_excel(output_path, index=False)

print("\n" + "=" * 55)
print("PREPROCESSING SELESAI")
print("=" * 55)

print(f"Jumlah data akhir: {len(df):,}")
print(f"Jumlah invoice unik: {df['InvoiceNo'].nunique():,}")
print(f"Jumlah produk unik: {df['StockCode'].nunique():,}")
print(f"Jumlah CustomerID kosong: {df['CustomerID'].isna().sum():,}")
print(f"\nFile hasil disimpan di: {output_path}")
