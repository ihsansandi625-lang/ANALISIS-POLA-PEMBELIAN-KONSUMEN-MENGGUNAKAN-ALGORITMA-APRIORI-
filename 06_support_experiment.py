
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules
import time

# ==========================================
# 1. MEMBACA TRANSACTION BASKET
# ==========================================
file_path = "dataset/Transaction_Basket.csv"

basket = pd.read_csv(
    file_path,
    index_col="InvoiceNo",
    dtype={"InvoiceNo": str},
    low_memory=False
)

basket = basket.astype(bool)

print("=" * 65)
print("EKSPERIMEN VARIASI MINIMUM SUPPORT")
print("=" * 65)

print(f"\nJumlah transaksi: {basket.shape[0]:,}")
print(f"Jumlah produk: {basket.shape[1]:,}")

# ==========================================
# 2. MENENTUKAN PARAMETER EKSPERIMEN
# ==========================================
support_values = [0.005, 0.01, 0.02, 0.03]
min_confidence = 0.50
min_lift = 1.00

results = []

# ==========================================
# 3. MENJALANKAN EKSPERIMEN
# ==========================================
for support_value in support_values:

    print("\n" + "=" * 65)
    print(f"EKSPERIMEN MINIMUM SUPPORT: {support_value:.3f}")
    print("=" * 65)

    start_time = time.time()

    # Menemukan frequent itemsets
    frequent_itemsets = apriori(
        basket,
        min_support=support_value,
        use_colnames=True,
        low_memory=True
    )

    itemset_count = len(frequent_itemsets)

    # Menghitung itemset yang dapat membentuk aturan
    has_combination = (
        not frequent_itemsets.empty
        and frequent_itemsets["itemsets"].apply(len).gt(1).any()
    )

    if has_combination:

        rules = association_rules(
            frequent_itemsets,
            metric="confidence",
            min_threshold=min_confidence
        )

        rules = rules[rules["lift"] >= min_lift]

    else:
        rules = pd.DataFrame()

    rule_count = len(rules)

    duration = time.time() - start_time

    # Menghitung ambang transaksi minimum
    min_transactions = int(
        support_value * len(basket) + 0.999999
    )

    print(f"Minimum support       : {support_value:.3%}")
    print(f"Minimum transaksi     : {min_transactions}")
    print(f"Frequent itemsets     : {itemset_count}")
    print(f"Association rules     : {rule_count}")
    print(f"Waktu proses          : {duration:.2f} detik")

    # Menyimpan hasil masing-masing eksperimen
    support_label = str(int(support_value * 1000)).zfill(3)

    frequent_itemsets.to_csv(
        f"dataset/Frequent_Itemsets_S{support_label}.csv",
        index=False
    )

    rules.to_csv(
        f"dataset/Association_Rules_S{support_label}.csv",
        index=False
    )

    results.append({
        "minimum_support": support_value,
        "minimum_confidence": min_confidence,
        "minimum_lift": min_lift,
        "minimum_transactions": min_transactions,
        "frequent_itemsets": itemset_count,
        "association_rules": rule_count,
        "processing_time_seconds": round(duration, 2)
    })

# ==========================================
# 4. RINGKASAN PERBANDINGAN
# ==========================================
summary = pd.DataFrame(results)

print("\n" + "=" * 65)
print("RINGKASAN HASIL EKSPERIMEN")
print("=" * 65)

print(summary.to_string(index=False))

summary.to_csv(
    "dataset/Support_Experiment_Results.csv",
    index=False
)

print("\n" + "=" * 65)
print("EKSPERIMEN SELESAI")
print("=" * 65)

print("Ringkasan disimpan:")
print("dataset/Support_Experiment_Results.csv")
