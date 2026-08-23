# Unitree A1 - ROS2 Pekiştirmeli Öğrenme (RL) Kontrolcüsü

Bu proje, Unitree A1 dört ayaklı (quadruped) robotunun sanal ortamda otonom hareket ve dengesini sağlamak amacıyla geliştirilmiş, **ROS 2** ve **Pekiştirmeli Öğrenme (Reinforcement Learning)** tabanlı bir kontrol mimarisidir. 

MuJoCo ortamında eğitilmiş bir yapay zeka modelinin (PPO), Gazebo simülatörü içindeki fiziksel robota "Sim-to-Sim" (Simülatörden Simülatöre) transferini gerçekleştirerek robotun dengede kalmasını ve yürümesini sağlar.

---

## 1. Simülasyon ve İletişim Mimarisi

Sistem, robotun matematiksel modellemesini ve karar mekanizmasını modüler bir yapıda ele alır:

*   **Sanal Fizik Ortamı:** Robotun ağırlık, eylemsizlik ve çarpışma özellikleri Gazebo (.sdf) üzerinden simüle edilir. Bacaklardaki toplam 12 eklemin her biri, Gazebo'nun yerleşik PID kontrolcü eklentileri (`JointPositionController`) ile pozisyon bazlı kontrol edilir.
*   **Haberleşme Köprüsü:** Gazebo'da hesaplanan fiziksel sensör verileri (IMU, Odometry, Joint States) ve kontrolcüden çıkan motor komutları, `ros_gz_bridge` kullanılarak gerçek zamanlı olarak ROS 2 topic'lerine çift yönlü aktarılır.
*   **Zeka Düğümü (Policy Node):** ROS 2 üzerinde çalışan Python tabanlı kontrolcüdür. Sensör verilerini dinler, yapay zeka modelinden geçirir ve saniyede 50 kez (50 Hz) robota yeni hedef açı komutları üretir.

## 2. Pekiştirmeli Öğrenme (RL) Entegrasyonu

Robotun motor hareket kararları, `Stable-Baselines3` ile eğitilmiş bir **PPO (Proximal Policy Optimization)** sinir ağı tarafından anlık olarak belirlenir.

*   **Gözlem Uzayı (Observation):** Model, doğru karar verebilmek için robotun son 3 anlık durumunu (history) kullanır. Her durum; eklem açıları (12), eklem hızları (12), yerçekimi vektörü (3), gövde açısal hızı (3) ve çizgisel hızdan (3) oluşur. Toplamda 99 elemanlı bir vektör işlenir.
*   **Koordinat Dönüşümleri:** Eğitilen modelin gerçek dünyayı doğru algılayabilmesi için, IMU'dan gelen quaternion verileri tersine çevrilerek yerçekimi vektörü robotun lokal eksenine yansıtılır.
*   **Veri Normalizasyonu:** Gelen ham sensör verileri, yapay zekaya sunulmadan önce eğitim aşamasından elde edilen `VecNormalize` istatistikleriyle (ortalama ve varyans) standart bir dağılıma çekilir.

## 3. Hareket (Locomotion) ve Güvenlik Mekanizmaları

Fizik motorları (MuJoCo ve Gazebo) arasındaki dinamik farklardan dolayı robotun sarsılmasını veya bacakların ters dönerek kilitlenmesini engellemek için özel güvenlik algoritmaları devrededir:

*   **Aksiyon Ölçekleme:** Modelden çıkan ham kararlar doğrudan motora verilmez. Robotun varsayılan "ayakta durma" postürü referans alınarak, bu kararlar belirli bir katsayı ile ölçeklenip hedef radyan açılarına dönüştürülür.
*   **Oran Sınırlayıcı (Rate Limiter):** PID kontrolcülerin aniden çok yüksek tork (kuvvet) uygulayıp robotu patlatmasını önlemek için, bir eklemin ardışık iki adım arasındaki maksimum açısal hız değişimi (`MAX_CTRL_DELTA`) katı bir şekilde sınırlandırılmıştır.
*   **Filtreleme:** Mevcut motor hedefi ile bir önceki adımın hedefi arasında düşük geçiren bir filtre (low-pass filter) uygulanarak, robotun pürüzsüz ve sarsıntısız hareket etmesi sağlanır.