# Unitree A1 RL Modelleri — Karşılaştırmalı Başarı Raporu

Oluşturulma Tarihi: 2026-12-20 17:14:06

## Genel Karne Özeti

| Model | Mod | Toplam Puan | Not | Hayatta Kalma | Sallanma (Roll/Pitch Std) | Hız Hatası (Vx RMSE) | Aksiyon Pürüzsüzlüğü |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `a1_stand` | `stand` | **89.91 / 100.0** | A (Çok İyi) | 100.0% | `0.955°` | `0.016 m/s` | `0.04` |
| `a1_walk` | `walk` | **62.76 / 100.0** | C (Orta) | 100.0% | `1.301°` | `0.3231 m/s` | `0.11` |
| `a1_omni` | `omni` | **91.4 / 100.0** | A+ (Üstün) | 100.0% | `2.458°` | `0.148 m/s` | `0.1121` |

## Model Bazlı Güçlü ve Zayıf Yönler

### `a1_stand` (89.91/100)
- **Güçlü Yönler (+):** Hayatta Kalma Oranı (30.0/30.0), Gövde Sallanması (Roll/Pitch Std) (20.0/20.0), Yerinde Sabit Kalma (XY Drift) (14.02/15.0), Aksiyon Pürüzsüzlüğü (Titreme) (8.33/10.0)
- **Geliştirilmesi Gerekenler (−):** Eklem Hız Eforu (Joint Vel RMS) (4.07/10.0, -5.93 ceza)

### `a1_walk` (62.76/100)
- **Güçlü Yönler (+):** Hayatta Kalma Oranı (25.0/25.0), Gövde Sallanması (Roll/Pitch Std) (20.0/20.0)
- **Geliştirilmesi Gerekenler (−):** İleri Hız Takip Hatası (Vx RMSE) (5.23/20.0, -14.77 ceza), Yanal Kayma (Lateral Drift) (1.47/10.0, -8.53 ceza), Yön Sapması (Yaw Drift) (0.0/10.0, -10.0 ceza)

### `a1_omni` (91.4/100)
- **Güçlü Yönler (+):** Hayatta Kalma Oranı (20.0/20.0), İleri/Geri Hız Takibi (Vx RMSE) (12.75/15.0), Yana Hareket Takibi (Vy RMSE) (12.76/15.0), Dönüş Hızı Takibi (Yaw Rate RMSE) (12.39/15.0), Gövde Sallanması (Roll/Pitch Std) (15.0/15.0), Durma Kararlılığı (Sıfır Komut Hızı) (10.0/10.0), Aksiyon Pürüzsüzlüğü (Titreme) (8.5/10.0)
- **Geliştirilmesi Gerekenler (−):** Belirgin zayıf kriter tespit edilmedi.
