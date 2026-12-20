"""
Unitree A1 RL Modelleri İçin Otomatik Değerlendirme ve Puanlama Kataloğu.

Simülatörden bağımsız (Gazebo/ROS 2 veya MuJoCo) zaman serisi verilerini alır,
standart quadruped lokomosyon metriklerini hesaplar, 100 puanlık rubrik ile
puanlar ve JSON + Markdown rapor üretir.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclasses.dataclass
class Sample:
    """Tek bir zaman adımında (örn. 50 Hz) kaydedilen robot durumu."""

    t: float  # Değerlendirme başlangıcından itibaren geçen süre (s)
    pos: Tuple[float, float, float]  # Dünya koordinatında (x, y, z) [m]
    rpy_deg: Tuple[float, float, float]  # (roll, pitch, yaw) [derece]
    lin_vel_body: Tuple[float, float, float]  # Gövde ekseninde (vx, vy, vz) [m/s]
    ang_vel_body: Tuple[float, float, float]  # Gövde ekseninde (wx, wy, wz) [rad/s]
    cmd_vel: Tuple[float, float, float]  # Hedef komut (cmd_vx, cmd_vy, cmd_wz)
    joint_pos: List[float]  # 12 eklem açısı [rad]
    joint_vel: List[float]  # 12 eklem hızı [rad/s]
    joint_cmd: List[float]  # 12 eklem hedef komutu [rad]
    joint_effort: Optional[List[float]] = None  # 12 eklem torku [Nm] (varsa)
    foot_contacts: Optional[List[bool]] = None  # [FL, FR, RL, RR] temas bilgisi (varsa)


@dataclasses.dataclass
class CriterionResult:
    name: str
    category: str
    raw_value: float
    unit: str
    max_points: float
    earned_points: float
    penalty_points: float
    verdict: str
    note: str


def _score_lower_is_better(
    value: float,
    max_pts: float,
    excellent: float,
    good: float,
    fair: float,
    poor: float,
) -> Tuple[float, str]:
    """Düşük değerin daha iyi olduğu metrikler için parçalı doğrusal puanlama."""
    if math.isnan(value):
        return 0.0, "Ölçülemedi"
    if value <= excellent:
        return max_pts, "Mükemmel"
    if value <= good:
        ratio = (value - excellent) / max(good - excellent, 1e-9)
        pts = max_pts * (1.0 - 0.25 * ratio)
        return round(pts, 2), "İyi (Hafif Ceza)"
    if value <= fair:
        ratio = (value - good) / max(fair - good, 1e-9)
        pts = max_pts * (0.75 - 0.40 * ratio)
        return round(pts, 2), "Orta (Belirgin Ceza)"
    if value <= poor:
        ratio = (value - fair) / max(poor - fair, 1e-9)
        pts = max_pts * (0.35 * (1.0 - ratio))
        return round(pts, 2), "Zayıf (Yüksek Ceza)"
    return 0.0, "Başarısız"


def _score_higher_is_better(
    value: float,
    max_pts: float,
    poor: float,
    fair: float,
    good: float,
    excellent: float,
) -> Tuple[float, str]:
    """Yüksek değerin daha iyi olduğu metrikler için parçalı doğrusal puanlama."""
    if math.isnan(value):
        return 0.0, "Ölçülemedi"
    if value >= excellent:
        return max_pts, "Mükemmel"
    if value >= good:
        ratio = (excellent - value) / max(excellent - good, 1e-9)
        pts = max_pts * (1.0 - 0.25 * ratio)
        return round(pts, 2), "İyi (Hafif Ceza)"
    if value >= fair:
        ratio = (good - value) / max(good - fair, 1e-9)
        pts = max_pts * (0.75 - 0.40 * ratio)
        return round(pts, 2), "Orta (Belirgin Ceza)"
    if value >= poor:
        ratio = (fair - value) / max(fair - poor, 1e-9)
        pts = max_pts * (0.35 * (1.0 - ratio))
        return round(pts, 2), "Zayıf (Yüksek Ceza)"
    return 0.0, "Başarısız"


def _letter_grade(score: float) -> str:
    if score >= 90:
        return "A+ (Üstün)"
    if score >= 80:
        return "A (Çok İyi)"
    if score >= 70:
        return "B (İyi)"
    if score >= 60:
        return "C (Orta)"
    if score >= 45:
        return "D (Zayıf)"
    return "F (Başarısız)"


def _unwrap_deg(angles_deg: np.ndarray) -> np.ndarray:
    return np.rad2deg(np.unwrap(np.deg2rad(angles_deg)))


def compute_raw_metrics(
    samples: List[Sample],
    target_duration: float,
    target_height: float = 0.28,
    fall_roll_pitch_deg: float = 55.0,
    fall_height_m: float = 0.12,
) -> Dict[str, Any]:
    """Kayıtlı örneklerden tüm ham sayısal metrikleri hesaplar."""
    if not samples:
        raise ValueError("Değerlendirme için hiç veri örneği toplanamadı.")

    ts = np.array([s.t for s in samples], dtype=np.float64)
    pos = np.array([s.pos for s in samples], dtype=np.float64)
    rpy = np.array([s.rpy_deg for s in samples], dtype=np.float64)
    v_body = np.array([s.lin_vel_body for s in samples], dtype=np.float64)
    w_body = np.array([s.ang_vel_body for s in samples], dtype=np.float64)
    cmd = np.array([s.cmd_vel for s in samples], dtype=np.float64)
    qvel = np.array([s.joint_vel for s in samples], dtype=np.float64)
    qcmd = np.array([s.joint_cmd for s in samples], dtype=np.float64)

    # Düşme tespiti (z yalnızca gerçek 3D yükseklik verisi varsa kontrol edilir)
    roll_abs = np.abs(rpy[:, 0])
    pitch_abs = np.abs(rpy[:, 1])
    has_valid_z = float(np.max(np.abs(pos[:, 2]))) > 1e-4
    if has_valid_z:
        fell_mask = (roll_abs > fall_roll_pitch_deg) | (pitch_abs > fall_roll_pitch_deg) | (pos[:, 2] < fall_height_m)
    else:
        fell_mask = (roll_abs > fall_roll_pitch_deg) | (pitch_abs > fall_roll_pitch_deg)
    fell_indices = np.where(fell_mask)[0]

    if len(fell_indices) > 0:
        first_fall_idx = int(fell_indices[0])
        fell = True
        survival_time = float(ts[first_fall_idx] - ts[0])
        valid_end = max(first_fall_idx, 1)
    else:
        fell = False
        survival_time = float(ts[-1] - ts[0])
        valid_end = len(samples)

    survival_ratio = min(100.0, max(0.0, (survival_time / max(target_duration, 1e-6)) * 100.0))

    # Düşmeden önceki geçerli dilim üzerinden kalite metriklerini hesapla
    pos_v = pos[:valid_end]
    rpy_v = rpy[:valid_end]
    v_v = v_body[:valid_end]
    w_v = w_body[:valid_end]
    cmd_v = cmd[:valid_end]
    qvel_v = qvel[:valid_end]
    qcmd_v = qcmd[:valid_end]

    # Gövde stabilitesi (sallanma)
    roll_std = float(np.std(rpy_v[:, 0]))
    pitch_std = float(np.std(rpy_v[:, 1]))
    rp_combined_std = float(math.sqrt(0.5 * (roll_std**2 + pitch_std**2)))
    rp_max_deg = float(max(np.max(np.abs(rpy_v[:, 0])), np.max(np.abs(rpy_v[:, 1]))))

    # Yükseklik kararlılığı (yalnızca 3D z verisi varsa)
    if has_valid_z:
        height_mean = float(np.mean(pos_v[:, 2]))
        height_mae = float(np.mean(np.abs(pos_v[:, 2] - target_height)))
        height_std = float(np.std(pos_v[:, 2]))
    else:
        height_mean = float("nan")
        height_mae = float("nan")
        height_std = float("nan")

    # Pozisyon kayması (stand için) ve yanal/yön sapması (walk için)
    xy_disp = pos_v[:, :2] - pos_v[0, :2]
    max_xy_drift = float(np.max(np.linalg.norm(xy_disp, axis=1)))
    total_distance_x = float(pos_v[-1, 0] - pos_v[0, 0])

    # Başlangıç yönüne göre yanal sapma
    yaw0_rad = math.radians(rpy_v[0, 2])
    c0, s0 = math.cos(-yaw0_rad), math.sin(-yaw0_rad)
    rel_x = xy_disp[:, 0] * c0 - xy_disp[:, 1] * s0
    rel_y = xy_disp[:, 0] * s0 + xy_disp[:, 1] * c0
    forward_progress = float(rel_x[-1])
    lateral_drift_max = float(np.max(np.abs(rel_y)))

    yaw_unwrapped = _unwrap_deg(rpy_v[:, 2])
    yaw_drift_deg = float(abs(yaw_unwrapped[-1] - yaw_unwrapped[0]))

    # Hız takip hataları (RMSE)
    vx_rmse = float(np.sqrt(np.mean((v_v[:, 0] - cmd_v[:, 0]) ** 2)))
    vy_rmse = float(np.sqrt(np.mean((v_v[:, 1] - cmd_v[:, 1]) ** 2)))
    wz_rmse = float(np.sqrt(np.mean((w_v[:, 2] - cmd_v[:, 2]) ** 2)))
    mean_vx = float(np.mean(v_v[:, 0]))

    # Sıfır komut anında durma kararlılığı (omni için)
    zero_cmd_mask = (np.abs(cmd_v[:, 0]) < 0.02) & (np.abs(cmd_v[:, 1]) < 0.02) & (np.abs(cmd_v[:, 2]) < 0.02)
    if np.any(zero_cmd_mask):
        stop_speed_rms = float(
            np.sqrt(
                np.mean(
                    v_v[zero_cmd_mask, 0] ** 2
                    + v_v[zero_cmd_mask, 1] ** 2
                    + (0.3 * w_v[zero_cmd_mask, 2]) ** 2
                )
            )
        )
    else:
        stop_speed_rms = float("nan")

    # Aksiyon pürüzsüzlüğü (komut değişim hızı - titreme ölçümü)
    if len(qcmd_v) > 1:
        cmd_diff = np.diff(qcmd_v, axis=0)
        action_rate = float(np.mean(np.linalg.norm(cmd_diff, axis=1)))
    else:
        action_rate = 0.0

    # Eklem hızı / mekanik efor göstergesi
    joint_vel_rms = float(np.sqrt(np.mean(qvel_v**2)))

    # Tork / güç verisi varsa Cost of Transport (CoT) hesapla
    efforts = [s.joint_effort for s in samples[:valid_end] if s.joint_effort and len(s.joint_effort) == 12]
    cot = float("nan")
    mean_power_w = float("nan")
    if len(efforts) == valid_end:
        tau = np.array(efforts, dtype=np.float64)
        inst_power = np.sum(np.abs(tau * qvel_v), axis=1)
        mean_power_w = float(np.mean(inst_power))
        mean_speed = float(np.mean(np.linalg.norm(v_v[:, :2], axis=1)))
        robot_mass_kg = 12.0  # Unitree A1 ~12 kg
        if mean_speed > 0.05:
            cot = float(mean_power_w / (robot_mass_kg * 9.81 * mean_speed))

    # Ayak temas simetrisi (FL, FR, RL, RR)
    contacts = [s.foot_contacts for s in samples[:valid_end] if s.foot_contacts and len(s.foot_contacts) == 4]
    gait_asymmetry = float("nan")
    if len(contacts) >= 10:
        c_arr = np.array(contacts, dtype=np.float64)
        duty_factors = np.mean(c_arr, axis=0)  # Her bacağın yerde kalma oranı
        # Sol-sağ simetri farkı: |FL - FR| + |RL - RR|
        gait_asymmetry = float(0.5 * (abs(duty_factors[0] - duty_factors[1]) + abs(duty_factors[2] - duty_factors[3])))

    return {
        "sample_count": len(samples),
        "valid_sample_count": valid_end,
        "target_duration_s": round(target_duration, 2),
        "survival_time_s": round(survival_time, 2),
        "survival_ratio_pct": round(survival_ratio, 2),
        "fell": fell,
        "roll_std_deg": round(roll_std, 3),
        "pitch_std_deg": round(pitch_std, 3),
        "roll_pitch_std_deg": round(rp_combined_std, 3),
        "roll_pitch_max_deg": round(rp_max_deg, 3),
        "height_mean_m": round(height_mean, 4) if not math.isnan(height_mean) else None,
        "height_mae_m": round(height_mae, 4) if not math.isnan(height_mae) else None,
        "height_std_m": round(height_std, 4) if not math.isnan(height_std) else None,
        "max_xy_drift_m": round(max_xy_drift, 4),
        "forward_progress_m": round(forward_progress, 3),
        "total_distance_x_m": round(total_distance_x, 3),
        "lateral_drift_max_m": round(lateral_drift_max, 4),
        "yaw_drift_deg": round(yaw_drift_deg, 2),
        "mean_vx_mps": round(mean_vx, 3),
        "vx_rmse_mps": round(vx_rmse, 4),
        "vy_rmse_mps": round(vy_rmse, 4),
        "wz_rmse_radps": round(wz_rmse, 4),
        "stop_speed_rms": round(stop_speed_rms, 4) if not math.isnan(stop_speed_rms) else None,
        "action_rate_rad": round(action_rate, 4),
        "joint_vel_rms_radps": round(joint_vel_rms, 4),
        "mean_power_w": round(mean_power_w, 2) if not math.isnan(mean_power_w) else None,
        "cost_of_transport": round(cot, 3) if not math.isnan(cot) else None,
        "gait_asymmetry": round(gait_asymmetry, 4) if not math.isnan(gait_asymmetry) else None,
    }


def score_model(mode: str, metrics: Dict[str, Any]) -> Dict[str, Any]:
    """Seçilen model tipi (stand / walk / omni) için 100 puanlık rubrik uygular."""
    mode = mode.lower().strip()
    criteria: List[CriterionResult] = []

    def add_lower(
        name: str,
        category: str,
        value: Optional[float],
        unit: str,
        max_pts: float,
        excellent: float,
        good: float,
        fair: float,
        poor: float,
        note: str,
    ):
        val = float("nan") if value is None else float(value)
        pts, verdict = _score_lower_is_better(val, max_pts, excellent, good, fair, poor)
        eff_max = 0.0 if math.isnan(val) else max_pts
        criteria.append(
            CriterionResult(
                name=name,
                category=category,
                raw_value=round(val, 4) if not math.isnan(val) else None,
                unit=unit,
                max_points=eff_max,
                earned_points=pts,
                penalty_points=round(eff_max - pts, 2),
                verdict=verdict,
                note=note,
            )
        )

    def add_higher(
        name: str,
        category: str,
        value: float,
        unit: str,
        max_pts: float,
        poor: float,
        fair: float,
        good: float,
        excellent: float,
        note: str,
    ):
        pts, verdict = _score_higher_is_better(value, max_pts, poor, fair, good, excellent)
        criteria.append(
            CriterionResult(
                name=name,
                category=category,
                raw_value=round(value, 4) if not math.isnan(value) else float("nan"),
                unit=unit,
                max_points=max_pts,
                earned_points=pts,
                penalty_points=round(max_pts - pts, 2),
                verdict=verdict,
                note=note,
            )
        )

    if mode == "stand":
        add_higher(
            "Hayatta Kalma Oranı",
            "Görev Başarısı",
            metrics["survival_ratio_pct"],
            "%",
            30.0,
            poor=25.0,
            fair=60.0,
            good=90.0,
            excellent=99.5,
            note="Test süresi boyunca düşmeden ayakta kalma oranı",
        )
        add_lower(
            "Gövde Sallanması (Roll/Pitch Std)",
            "Stabilite",
            metrics["roll_pitch_std_deg"],
            "°",
            20.0,
            excellent=1.0,
            good=2.5,
            fair=5.0,
            poor=10.0,
            note="Dururken gövdenin sağa-sola/öne-arkaya salınımı",
        )
        add_lower(
            "Yükseklik Sapması (Height MAE)",
            "Stabilite",
            metrics["height_mae_m"],
            "m",
            15.0,
            excellent=0.02,
            good=0.04,
            fair=0.07,
            poor=0.12,
            note="Hedef gövde yüksekliğinden ortalama sapma",
        )
        add_lower(
            "Yerinde Sabit Kalma (XY Drift)",
            "Doğrusallık",
            metrics["max_xy_drift_m"],
            "m",
            15.0,
            excellent=0.05,
            good=0.12,
            fair=0.25,
            poor=0.50,
            note="Durduğu yerden yatay düzlemde sürüklenme miktarı",
        )
        add_lower(
            "Aksiyon Pürüzsüzlüğü (Titreme)",
            "Hareket Kalitesi",
            metrics["action_rate_rad"],
            "rad/adım",
            10.0,
            excellent=0.02,
            good=0.05,
            fair=0.10,
            poor=0.20,
            note="Ardışık eklem komutları arası değişim (jitter)",
        )
        add_lower(
            "Eklem Hız Eforu (Joint Vel RMS)",
            "Enerji / Sağlık",
            metrics["joint_vel_rms_radps"],
            "rad/s",
            10.0,
            excellent=0.15,
            good=0.40,
            fair=0.80,
            poor=1.50,
            note="Dururken eklemlerin gereksiz hareket / titreme hızı",
        )

    elif mode == "walk":
        add_higher(
            "Hayatta Kalma Oranı",
            "Görev Başarısı",
            metrics["survival_ratio_pct"],
            "%",
            25.0,
            poor=25.0,
            fair=60.0,
            good=90.0,
            excellent=99.5,
            note="Yürüyüş testi boyunca düşmeden ilerleme",
        )
        add_lower(
            "İleri Hız Takip Hatası (Vx RMSE)",
            "Görev Başarısı",
            metrics["vx_rmse_mps"],
            "m/s",
            20.0,
            excellent=0.08,
            good=0.15,
            fair=0.28,
            poor=0.45,
            note="Hedef ileri hız (cmd_vx) ile gerçekleşen hız farkı",
        )
        add_lower(
            "Gövde Sallanması (Roll/Pitch Std)",
            "Stabilite",
            metrics["roll_pitch_std_deg"],
            "°",
            20.0,
            excellent=2.0,
            good=4.5,
            fair=8.0,
            poor=14.0,
            note="Yürürken gövdenin yalpalama / sallanma miktarı",
        )
        add_lower(
            "Yanal Kayma (Lateral Drift)",
            "Doğrusallık",
            metrics["lateral_drift_max_m"],
            "m",
            10.0,
            excellent=0.15,
            good=0.35,
            fair=0.75,
            poor=1.50,
            note="Düz çizgiden sağa/sola maksimum sapma",
        )
        add_lower(
            "Yön Sapması (Yaw Drift)",
            "Doğrusallık",
            metrics["yaw_drift_deg"],
            "°",
            10.0,
            excellent=5.0,
            good=12.0,
            fair=25.0,
            poor=45.0,
            note="Yürüyüş boyunca baş açısının dönme miktarı",
        )
        add_lower(
            "Aksiyon Pürüzsüzlüğü (Titreme)",
            "Hareket Kalitesi",
            metrics["action_rate_rad"],
            "rad/adım",
            10.0,
            excellent=0.06,
            good=0.12,
            fair=0.20,
            poor=0.32,
            note="Eklem komutlarındaki sertlik / titreme",
        )
        add_lower(
            "Dikey Zıplama (Height Std)",
            "Stabilite",
            metrics["height_std_m"],
            "m",
            5.0,
            excellent=0.015,
            good=0.030,
            fair=0.055,
            poor=0.100,
            note="Yürürken gövdenin yukarı-aşağı zıplama genliği",
        )

    elif mode == "omni":
        add_higher(
            "Hayatta Kalma Oranı",
            "Görev Başarısı",
            metrics["survival_ratio_pct"],
            "%",
            20.0,
            poor=25.0,
            fair=60.0,
            good=90.0,
            excellent=99.5,
            note="Tüm çok yönlü manevra parkurunda düşmeme oranı",
        )
        add_lower(
            "İleri/Geri Hız Takibi (Vx RMSE)",
            "Görev Başarısı",
            metrics["vx_rmse_mps"],
            "m/s",
            15.0,
            excellent=0.10,
            good=0.18,
            fair=0.30,
            poor=0.45,
            note="İleri/geri komutlarını takip doğruluğu",
        )
        add_lower(
            "Yana Hareket Takibi (Vy RMSE)",
            "Görev Başarısı",
            metrics["vy_rmse_mps"],
            "m/s",
            15.0,
            excellent=0.10,
            good=0.18,
            fair=0.30,
            poor=0.45,
            note="Sağa/sola (strafe) komutlarını takip doğruluğu",
        )
        add_lower(
            "Dönüş Hızı Takibi (Yaw Rate RMSE)",
            "Görev Başarısı",
            metrics["wz_rmse_radps"],
            "rad/s",
            15.0,
            excellent=0.15,
            good=0.30,
            fair=0.50,
            poor=0.85,
            note="Yerinde dönüş (angular z) komutlarını takip doğruluğu",
        )
        add_lower(
            "Gövde Sallanması (Roll/Pitch Std)",
            "Stabilite",
            metrics["roll_pitch_std_deg"],
            "°",
            15.0,
            excellent=2.5,
            good=5.0,
            fair=9.0,
            poor=15.0,
            note="Manevralar sırasında gövde dengesi",
        )
        stop_rms = metrics["stop_speed_rms"] if metrics["stop_speed_rms"] is not None else float("nan")
        add_lower(
            "Durma Kararlılığı (Sıfır Komut Hızı)",
            "Stabilite",
            stop_rms,
            "m/s",
            10.0,
            excellent=0.05,
            good=0.12,
            fair=0.22,
            poor=0.40,
            note="Komut 0 verildiğinde kaymadan durabilme",
        )
        add_lower(
            "Aksiyon Pürüzsüzlüğü (Titreme)",
            "Hareket Kalitesi",
            metrics["action_rate_rad"],
            "rad/adım",
            10.0,
            excellent=0.07,
            good=0.14,
            fair=0.22,
            poor=0.35,
            note="Komut geçişlerinde ve yürüyüşte eklem yumuşaklığı",
        )
    else:
        raise ValueError(f"Desteklenmeyen mod: {mode}. 'stand', 'walk' veya 'omni' olmalı.")

    raw_earned = sum(c.earned_points for c in criteria)
    raw_max = sum(c.max_points for c in criteria)
    if raw_max > 0:
        total_earned = round((raw_earned / raw_max) * 100.0, 2)
    else:
        total_earned = 0.0
    total_max = 100.0
    total_penalty = round(total_max - total_earned, 2)

    return {
        "mode": mode,
        "total_score": total_earned,
        "max_score": total_max,
        "total_penalty": total_penalty,
        "grade": _letter_grade(total_earned),
        "criteria": [dataclasses.asdict(c) for c in criteria],
    }


def render_single_report_md(
    mode: str,
    model_name: str,
    timestamp: str,
    metrics: Dict[str, Any],
    scorecard: Dict[str, Any],
) -> str:
    """Tek bir model için okunabilir Markdown değerlendirme raporu üretir."""
    lines = [
        f"# Unitree A1 RL Değerlendirme Raporu — `{model_name}`",
        "",
        f"- **Test Modu:** `{mode}`",
        f"- **Tarih:** {timestamp}",
        f"- **Toplam Puan:** **{scorecard['total_score']} / {scorecard['max_score']}** ({scorecard['grade']})",
        f"- **Toplam Ceza Puanı:** -{scorecard['total_penalty']}",
        f"- **Hayatta Kalma:** {metrics['survival_time_s']} s / {metrics['target_duration_s']} s "
        f"({'DÜŞTÜ' if metrics['fell'] else 'BAŞARILI'})",
        "",
        "## 1. Puanlama Kataloğu (Rubrik Sonuçları)",
        "",
        "| Kategori | Kriter | Ölçülen Değer | Puan | Ceza | Durum |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ]

    for c in scorecard["criteria"]:
        val_str = "N/A" if c["raw_value"] is None or (isinstance(c["raw_value"], float) and math.isnan(c["raw_value"])) else f"{c['raw_value']} {c['unit']}"
        pen_str = f"-{c['penalty_points']}" if c["penalty_points"] > 0 else "0"
        lines.append(
            f"| {c['category']} | {c['name']} | `{val_str}` | **{c['earned_points']} / {c['max_points']}** | {pen_str} | {c['verdict']} |"
        )

    lines.extend(
        [
            "",
            "## 2. Detaylı Ham Telemetri Özeti",
            "",
            "| Metrik | Değer |",
            "| :--- | :---: |",
            f"| Roll Std / Pitch Std / Maks. Eğim | `{metrics['roll_std_deg']}°` / `{metrics['pitch_std_deg']}°` / `{metrics['roll_pitch_max_deg']}°` |",
            f"| Ortalama Gövde Yüksekliği (z) | `{metrics['height_mean_m']} m` (std: `{metrics['height_std_m']} m`) |"
            if metrics.get("height_mean_m") is not None
            else "| Ortalama Gövde Yüksekliği (z) | `N/A (2D Odometri)` |",
            f"| İlerleme Mesafesi / Yanal Sapma | `{metrics['forward_progress_m']} m` / `{metrics['lateral_drift_max_m']} m` |",
            f"| Yön Sapması (Yaw Drift) | `{metrics['yaw_drift_deg']}°` |",
            f"| Ortalama İleri Hız (Vx) | `{metrics['mean_vx_mps']} m/s` |",
            f"| Hız RMSE (Vx / Vy / Wz) | `{metrics['vx_rmse_mps']}` / `{metrics['vy_rmse_mps']}` / `{metrics['wz_rmse_radps']}` |",
            f"| Aksiyon Pürüzsüzlüğü (Action Rate) | `{metrics['action_rate_rad']} rad/adım` |",
            f"| Eklem Hız RMS | `{metrics['joint_vel_rms_radps']} rad/s` |",
        ]
    )

    if metrics.get("cost_of_transport") is not None:
        lines.append(f"| Cost of Transport (CoT) | `{metrics['cost_of_transport']}` (Ort. Güç: `{metrics['mean_power_w']} W`) |")
    if metrics.get("gait_asymmetry") is not None:
        lines.append(f"| Yürüyüş Asimetrisi (Sol-Sağ Fark) | `{metrics['gait_asymmetry']}` |")

    lines.append("")
    return "\n".join(lines)


def generate_comparison_report(results_dir: Path) -> Optional[Path]:
    """Kayıtlı en güncel stand, walk ve omni JSON sonuçlarını tek raporda birleştirir."""
    latest_by_mode: Dict[str, Dict[str, Any]] = {}
    for mode in ("stand", "walk", "omni"):
        files = sorted(results_dir.glob(f"{mode}_*.json"))
        if files:
            with open(files[-1], "r", encoding="utf-8") as f:
                latest_by_mode[mode] = json.load(f)

    if not latest_by_mode:
        return None

    lines = [
        "# Unitree A1 RL Modelleri — Karşılaştırmalı Başarı Raporu",
        "",
        f"Oluşturulma Tarihi: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## Genel Karne Özeti",
        "",
        "| Model | Mod | Toplam Puan | Not | Hayatta Kalma | Sallanma (Roll/Pitch Std) | Hız Hatası (Vx RMSE) | Aksiyon Pürüzsüzlüğü |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for mode, data in latest_by_mode.items():
        m = data["metrics"]
        s = data["scorecard"]
        lines.append(
            f"| `{data['model_name']}` | `{mode}` | **{s['total_score']} / {s['max_score']}** | {s['grade']} | "
            f"{m['survival_ratio_pct']}% | `{m['roll_pitch_std_deg']}°` | `{m['vx_rmse_mps']} m/s` | `{m['action_rate_rad']}` |"
        )

    lines.append("")
    lines.append("## Model Bazlı Güçlü ve Zayıf Yönler")
    lines.append("")

    for mode, data in latest_by_mode.items():
        s = data["scorecard"]
        strong = [c for c in s["criteria"] if c["max_points"] > 0 and c["earned_points"] >= 0.8 * c["max_points"]]
        weak = [c for c in s["criteria"] if c["max_points"] > 0 and c["earned_points"] < 0.7 * c["max_points"]]
        lines.append(f"### `{data['model_name']}` ({s['total_score']}/100)")
        if strong:
            lines.append("- **Güçlü Yönler (+):** " + ", ".join(f"{c['name']} ({c['earned_points']}/{c['max_points']})" for c in strong))
        if weak:
            lines.append("- **Geliştirilmesi Gerekenler (−):** " + ", ".join(f"{c['name']} ({c['earned_points']}/{c['max_points']}, -{c['penalty_points']} ceza)" for c in weak))
        if not weak:
            lines.append("- **Geliştirilmesi Gerekenler (−):** Belirgin zayıf kriter tespit edilmedi.")
        lines.append("")

    out_path = results_dir / "comparison_report.md"
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def save_evaluation(
    output_dir: str | Path,
    mode: str,
    model_name: str,
    metrics: Dict[str, Any],
    scorecard: Dict[str, Any],
) -> Tuple[Path, Path, Optional[Path]]:
    """JSON, tekil Markdown raporu ve karşılaştırma raporunu diske yazar."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_str = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    human_ts = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    payload = {
        "mode": mode,
        "model_name": model_name,
        "timestamp": human_ts,
        "metrics": metrics,
        "scorecard": scorecard,
    }

    json_path = out_dir / f"{mode}_{ts_str}.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    md_content = render_single_report_md(mode, model_name, human_ts, metrics, scorecard)
    md_path = out_dir / f"{mode}_{ts_str}.md"
    md_path.write_text(md_content, encoding="utf-8")

    comp_path = generate_comparison_report(out_dir)
    return json_path, md_path, comp_path


def format_terminal_summary(mode: str, model_name: str, metrics: Dict[str, Any], scorecard: Dict[str, Any]) -> str:
    """Terminale okunaklı özet tablo üretir."""
    bar = "=" * 78
    lines = [
        "",
        bar,
        f"  A1 RL OTOMATİK DEĞERLENDİRME SONUCU | Model: {model_name} ({mode})",
        bar,
        f"  TOPLAM PUAN : {scorecard['total_score']} / {scorecard['max_score']}   [{scorecard['grade']}]   (Ceza: -{scorecard['total_penalty']})",
        f"  HAYATTA KALMA: {metrics['survival_time_s']}s / {metrics['target_duration_s']}s ({'DÜŞTÜ' if metrics['fell'] else 'BAŞARILI'})",
        "-" * 78,
        f"  {'Kriter':<36} {'Ölçüm':>14} {'Puan':>12}  {'Durum'}",
        "-" * 78,
    ]
    for c in scorecard["criteria"]:
        val_str = "N/A" if c["raw_value"] is None or (isinstance(c["raw_value"], float) and math.isnan(c["raw_value"])) else f"{c['raw_value']} {c['unit']}"
        pts_str = f"{c['earned_points']:.1f}/{c['max_points']:.0f}"
        lines.append(f"  {c['name']:<36} {val_str:>14} {pts_str:>12}  {c['verdict']}")
    lines.append(bar)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Kayıtlı A1 RL değerlendirme JSON'larından karşılaştırma raporu üretir.")
    parser.add_argument("--results-dir", default="/home/halit/a1_ws/eval_results", help="JSON sonuç klasörü")
    args = parser.parse_args()
    comp = generate_comparison_report(Path(args.results_dir))
    if comp:
        print(f"Karşılaştırma raporu güncellendi: {comp}")
    else:
        print(f"'{args.results_dir}' klasöründe henüz değerlendirme JSON dosyası bulunamadı.")


if __name__ == "__main__":
    main()
