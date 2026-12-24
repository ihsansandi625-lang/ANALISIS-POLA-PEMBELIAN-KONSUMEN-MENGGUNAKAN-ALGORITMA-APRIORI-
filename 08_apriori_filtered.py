
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
import time

# ==========================================
# 1. MEMBACA TRANSACTION BASKET
# ==========================================
basket = pd.read_csv(
    "dataset/Transaction_Basket.csv",
    index_col="InvoiceNo",
    dtype={"InvoiceNo": str},
    low_memory=False
)

basket.columns = basket.columns.astype(str)

print("=" * 65)
print("APRIORI SETELAH PENYARINGAN ITEM NON-PRODUK")
print("=" * 65)

print("Transaksi awal :", len(basket))
print("Produk awal    :", len(basket.columns))

# ==========================================
# 2. MENGECUALIKAN ITEM NON-PRODUK
# ==========================================
non_product_codes = [
    "AMAZONFEE",
    "B",
    "BANK CHARGES",
    "C2",
    "DOT",
    "M",
    "m",
    "POST"
]

existing_codes = [
    code for code in non_product_codes
    if code in basket.columns
]

print("\nKode non-produk yang ditemukan:")
print(existing_codes)

filtered_basket = basket.drop(
    columns=existing_codes,
    errors="ignore"
)

# Hapus transaksi yang menjadi kosong setelah penyaringan
filtered_basket = filtered_basket.loc[
    filtered_basket.any(axis=1)
]

filtered_basket = filtered_basket.astype(bool)

print("\nTransaksi setelah filter:", len(filtered_basket))
print("Produk setelah filter   :", len(filtered_basket.columns))

# ==========================================
# 3. MENJALANKAN ALGORITMA APRIORI
# ==========================================
min_support = 0.01
min_confidence = 0.50
min_lift = 1.00

start = time.time()

frequent_itemsets = apriori(
    filtered_basket,
    min_support=min_support,
    use_colnames=True,
    low_memory=True
)

if (
    not frequent_itemsets.empty
    and frequent_itemsets["itemsets"].apply(len).gt(1).any()
):
    rules = association_rules(
        frequent_itemsets,
        metric="confidence",
        min_threshold=min_confidence
    )

    rules = rules[rules["lift"] >= min_lift]
else:
    rules = pd.DataFrame()

duration = time.time() - start

# ==========================================
# 4. MENYIMPAN HASIL
# ==========================================
filtered_basket.to_csv(
    "dataset/Transaction_Basket_Filtered.csv"
)

frequent_itemsets.to_csv(
    "dataset/Frequent_Itemsets_Filtered.csv",
    index=False
)

rules.to_csv(
    "dataset/Association_Rules_Filtered.csv",
    index=False
)

# ==========================================
# 5. RINGKASAN
# ==========================================
print("\n" + "=" * 65)
print("HASIL APRIORI SETELAH PENYARINGAN")
print("=" * 65)

print("Minimum support    :", min_support)
print("Minimum confidence :", min_confidence)
print("Minimum lift       :", min_lift)
print("Frequent itemsets  :", len(frequent_itemsets))
print("Association rules  :", len(rules))
print("Waktu proses       :", round(duration, 2), "detik")

if not rules.empty:
    print("\nTOP 10 RULES BERDASARKAN LIFT:")

    top_rules = rules.sort_values(
        ["lift", "confidence"],
        ascending=False
    ).head(10)

    print(
        top_rules[
            ["antecedents", "consequents",
             "support", "confidence", "lift"]
        ].to_string(index=False)
    )

print("\nFile berhasil disimpan.")
print("=" * 65)
