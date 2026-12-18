# Unitree A1 - ROS 2 Pekiştirmeli Öğrenme (RL) Kontrolcüsü

Bu proje, Unitree A1 dört ayaklı (quadruped) robotunun sanal ortamda otonom hareket ve dengesini sağlamak amacıyla geliştirilmiş, **ROS 2** ve **Pekiştirmeli Öğrenme (Reinforcement Learning)** tabanlı bir kontrol mimarisidir. 

MuJoCo ortamında eğitilmiş yapay zeka modellerinin (PPO), Gazebo simülatörü içindeki fiziksel robota "Sim-to-Sim" (Simülatörden Simülatöre) transferini gerçekleştirerek robotun dengede kalmasını (stand) ve belirlenen hedef hızlarda yürümesini (walk) sağlar.

---

## 1. Simülasyon ve İletişim Mimarisi

Sistem, robotun matematiksel modellemesini ve karar mekanizmasını modüler bir yapıda ele alır:

*   **Sanal Fizik Ortamı:** Robotun ağırlık, eylemsizlik ve çarpışma özellikleri Gazebo (.sdf) üzerinden simüle edilir. Bacaklardaki toplam 12 eklemin her biri, Gazebo'nun yerleşik PID kontrolcü eklentileri (`JointPositionController`) ile pozisyon bazlı kontrol edilir.
*   **Haberleşme Köprüsü:** Gazebo'da hesaplanan fiziksel sensör verileri (IMU, Odometry, Joint States) ve kontrolcüden çıkan motor komutları, `ros_gz_bridge` kullanılarak gerçek zamanlı olarak ROS 2 topic'lerine çift yönlü aktarılır.
*   **Zeka Düğümü (Policy Node):** ROS 2 üzerinde çalışan Python tabanlı kontrolcüdür. Sensör verilerini dinler, yapay zeka modelinden geçirir ve saniyede 50 kez (50 Hz) robota yeni hedef açı komutları üretir.

---

## 2. Pekiştirmeli Öğrenme (RL) Entegrasyonu

Robotun motor hareket kararları, `Stable-Baselines3` ile eğitilmiş **PPO (Proximal Policy Optimization)** sinir ağları tarafından anlık olarak belirlenir. Sistem hem statik denge (Stand) hem de dinamik yürüyüş (Walk) modellerini destekleyecek şekilde tasarlanmıştır.

*   **Gelişmiş Gözlem Uzayı (Observation):** Yürüyüş modelinin doğru karar verebilmesi için robottan alınan veriler 135 elemanlı kapsamlı bir vektöre dönüştürülür:
    *   **Kinematik ve Hız Geçmişi (108 Eleman):** Robotun son 3 anlık durumu (history) tutulur. Her kare; eklem açıları (12), eklem hızları (12), yerçekimi vektörü (3), gövde açısal hızı (3), çizgisel hız (3) ve hedef yürüyüş hızından (3) oluşur ($36 \times 3 = 108$).
    *   **Yürüyüş Fazı / Ritim Saati (2 Eleman):** Robotun adım ritmini (Trot) senkronize edebilmesi için sinüs ve kosinüs dalgalarından oluşan bir zamanlayıcı (`gait phase clock`) modele beslenir.
    *   **Arazi Yükseklik Taraması - Scandots (25 Eleman):** Robotun gövdesinin altındaki ve önündeki 5x5'lik ızgaradan yer yüksekliğini okuyan sanal bir derinlik/lidar sensörü dizilimidir.
*   **Koordinat Dönüşümleri:** Eğitilen modelin gerçek dünyayı doğru algılayabilmesi için, Gazebo IMU'sundan gelen quaternion verileri tersine çevrilerek yerçekimi vektörü robotun lokal eksenine yansıtılır. Aynı işlem global odometri hız verilerinin lokal gövde hızına dönüştürülmesinde de uygulanır.
*   **Veri Normalizasyonu:** Gelen ham sensör verileri, yapay zekaya sunulmadan önce eğitim aşamasından elde edilen `VecNormalize` istatistikleriyle (ortalama ve varyans) standart bir dağılıma çekilir.

---

## 3. Hareket (Locomotion) ve Güvenlik Mekanizmaları

Fizik motorları (MuJoCo ve Gazebo) arasındaki dinamik farklardan dolayı robotun sarsılmasını veya bacakların ters dönerek kilitlenmesini engellemek için özel güvenlik algoritmaları devrededir:

*   **Başlangıç Gecikmesi (Startup Delay):** Simülasyon başladığında robot havadan bırakılır. RL modelinin ani sensör verileriyle (örneğin düşme anındaki devasa ivme değerleri) hatalı kararlar vermesini önlemek için sistem ilk 2 saniye boyunca RL'i bekletir. Bu sürede robot bükülü (crouch) bekleme postüründe yere inip dengesini bulur, ardından yapay zeka kontrolü devralır.
*   **Aksiyon Ölçekleme:** Modelden çıkan ham kararlar (`[-1.0, 1.0]`) doğrudan motora verilmez. Robotun varsayılan "ayakta durma" postürü referans alınarak, bu kararlar belirli bir katsayı (`action_scale = 0.6`) ile ölçeklenip hedef radyan açılarına dönüştürülür.
*   **Oran Sınırlayıcı (Rate Limiter):** PID kontrolcülerin aniden çok yüksek tork uygulayıp robotu patlatmasını önlemek için, bir eklemin ardışık iki adım arasındaki maksimum açısal hız değişimi (`MAX_CTRL_DELTA = 0.075`) katı bir şekilde sınırlandırılmıştır.
*   **Filtreleme:** Mevcut motor hedefi ile bir önceki adımın hedefi arasında düşük geçiren bir filtre (low-pass filter) uygulanarak, robotun pürüzsüz ve sarsıntısız hareket etmesi sağlanır.

---

## 4. Eğitilmiş Modelleri Çalıştırma

### Derleme

Modelleri çalıştırmadan önce ROS 2 paketi derlenmeli ve kurulum dosyaları kaynak ortamına eklenmelidir:

```bash
cd /home/halit/a1_ws
colcon build --symlink-install
source /opt/ros/jazzy/setup.bash
source install/setup.bash
```

### Ayakta Denge Modeli

Ayakta dengede kalmak için Stand modunu başlatır:

```bash
cd /home/halit/a1_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch a1_rl_controller a1_stand.launch.py
```

Varsayılan olarak şu dosyalar kullanılır:

* Model: `src/a1_rl_controller/rl_model/a1_stand.zip`
* VecNormalize istatistikleri: `src/a1_rl_controller/rl_model/a1_vecnorm.pkl`

### Yürüyüş Modeli

Sabit ileri yürüyüş modelini başlatır:

```bash
cd /home/halit/a1_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch a1_rl_controller a1_walk.launch.py
```

Varsayılan olarak şu dosyalar kullanılır:

* Model: `src/a1_rl_controller/rl_model/a1_walk.zip`
* VecNormalize istatistikleri: `src/a1_rl_controller/rl_model/a1_walk_vecnorm.pkl`

### Fare Kontrolü ile Omni Modeli

İleri/geri, yana hareket ve dönüş komutlarını fareyle göndermek için Omni modunu başlatır:

```bash
cd /home/halit/a1_ws
source /opt/ros/jazzy/setup.bash
source install/setup.bash
ros2 launch a1_rl_controller a1_omni.launch.py
```

Pygame kontrol penceresi açılır:

* **Sol tık + fare hareketi:** İleri, geri ve yana hareket
* **Sağ tık + fare hareketi:** Yerinde dönüş
* **Tık yok:** Robot durur

Varsayılan olarak şu dosyalar kullanılır:

* Model: `src/a1_rl_controller/rl_model/a1_omni.zip`
* VecNormalize istatistikleri: `src/a1_rl_controller/rl_model/a1_omni_vecnorm.pkl`
