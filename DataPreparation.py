import pandas as pd

# 1. Dosya yollarını tanımla
train_path = r"C:\Users\erenf\bitirme-2\01_KisSezonlari\Egitim_Seti_2021_2024_Birlesik.csv"
test_path = r"C:\Users\erenf\bitirme-2\01_KisSezonlari\Kis_2025.csv"

print(">>> Veriler işleniyor...")
df_train = pd.read_csv(train_path)
df_test = pd.read_csv(test_path)

# 2. Eğitim setini olduğu gibi koru (Zaten 4 yılın Aralık, Ocak, Şubat verisi)
df_train.to_csv('train_winter_full.csv', index=False)

# 3. Test setini (2025 Kışı) aylara böl
test_dec = df_test[df_test['MO'] == 12].copy() # Aralık 2024
test_jan = df_test[df_test['MO'] == 1].copy()  # Ocak 2025
test_feb = df_test[df_test['MO'] == 2].copy()  # Şubat 2025

# 4. Dosyaları kaydet
test_dec.to_csv('test_2025_dec.csv', index=False)
test_jan.to_csv('test_2025_jan.csv', index=False)
test_feb.to_csv('test_2025_feb.csv', index=False)

print("\n>>> İŞLEM BAŞARIYLA TAMAMLANDI!")
print(f"Eğitim Seti: train_winter_full.csv ({len(df_train)} satır)")
print(f"Aralık Testi: test_2025_dec.csv ({len(test_dec)} satır)")
print(f"Ocak Testi: test_2025_jan.csv ({len(test_jan)} satır)")
print(f"Şubat Testi: test_2025_feb.csv ({len(test_feb)} satır)")