
import pandas as pd

# ==========================================
# 1. MEMBACA DATA HASIL PREPROCESSING
# ==========================================
file_path = "dataset/Online_Retail_Cleaned.xlsx"
df = pd.read_excel(file_path, engine="openpyxl")

print("=" * 60)
print("PEMBENTUKAN TRANSACTION BASKET")
print("=" * 60)

print(f"\nJumlah baris data: {len(df):,}")
print(f"Jumlah invoice unik: {df['InvoiceNo'].nunique():,}")
print(f"Jumlah produk unik: {df['StockCode'].nunique():,}")

# ==========================================
# 2. MEMBUAT MATRIKS TRANSAKSI
# ==========================================
# Setiap baris = satu invoice
# Setiap kolom = satu produk
# Nilai = jumlah produk dalam invoice

basket = df.pivot_table(
    index="InvoiceNo",
    columns="StockCode",
    values="Quantity",
    aggfunc="sum",
    fill_value=0
)

# ==========================================
# 3. KONVERSI MENJADI DATA BINER
# ==========================================
# 1 = produk dibeli
# 0 = produk tidak dibeli

basket = (basket > 0).astype(int)

# ==========================================
# 4. INFORMASI HASIL TRANSACTION BASKET
# ==========================================
print("\n" + "=" * 60)
print("HASIL TRANSACTION BASKET")
print("=" * 60)

print("\nUkuran matriks:")
print(basket.shape)

print("\nJumlah transaksi:")
print(basket.shape[0])

print("\nJumlah produk:")
print(basket.shape[1])

print("\nContoh 5 transaksi pertama:")
print(basket.head())

# ==========================================
# 5. PEMERIKSAAN MATRIKS
# ==========================================
print("\nJumlah nilai 1 (produk dibeli):")
print(int(basket.sum().sum()))

print("\nJumlah nilai 0 (produk tidak dibeli):")
print(int((basket == 0).sum().sum()))

print("\nJumlah nilai kosong:")
print(int(basket.isnull().sum().sum()))

# ==========================================
# 6. MENYIMPAN HASIL
# ==========================================
output_path = "dataset/Transaction_Basket.csv"
basket.to_csv(output_path, index=True)

print("\n" + "=" * 60)
print("TRANSACTION BASKET BERHASIL DIBUAT")
print("=" * 60)

print(f"File disimpan di: {output_path}")
