from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_ROOT = PROJECT_ROOT / "data" / "raw"
DATA_ROOT = PROJECT_ROOT / "data" / "processed"
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts"
RUN_ROOT = PROJECT_ROOT / "runs"
BATCH_ROOT = ARTIFACT_ROOT / "llm_batches"

# The physical fault definitions are configured only for the eight classes
# used in the present beam-chopper study.
FAULTS = [
    ("A", "正常轴承"),
    ("B-4", "外圈单点点蚀-直径0.8mm深0.5mm"),
    ("D-4", "外圈剥落-宽1.2cm深0.5mm"),
    ("E-3", "外圈裂纹-宽1mm深3mm"),
    ("F", "滚动体多点蚀-直径0.2/0.5/1mm深0.5mm"),
    ("J-5", "滚动体单点点蚀-直径1mm深0.5mm"),
    ("K-1", "滚动体剥落-宽1mm"),
    ("L-2", "保持架断裂-深5mm"),
]
# 与FAULTS顺序一一对应，只编码Source知识图中的故障机理语义，不包含Target样本信息。
CLASS_MECHANISM_NAMES = [
    "healthy_contact",
    "localized_outer_race_contact",
    "extended_outer_race_material_loss",
    "outer_race_crack",
    "rolling_element_distributed_pitting",
    "rolling_element_localized_pitting",
    "rolling_element_material_loss",
    "cage_fracture_interaction",
]
CONDITIONS = ("S1", "S2", "S3")
CONDITION_RPM = {"S1": 200, "S2": 400, "S3": 600}
LOAD_DESCRIPTION = "L3：2个砝码"
PRESSURE_DESCRIPTION = "P1（原始数据目录标记；测试计划书未给出其物理量定义）"
CHANNELS = ("CH1", "CH2", "CH3", "CH4")
CHANNEL_DESCRIPTION = "4个振动加速度传感器；现有文档未给出CH1–CH4与测点/方向的具体对应关系"
SAMPLING_RATE_HZ = 20000
INPUT_CHANNELS = 4
WINDOW_SIZE = 1024
LEVELS = ("evidence", "phenomenon", "mechanism")

ONTOLOGY = {
    "evidence": {
        "rms_high": ["rms升高", "能量增强"],
        "peak_high": ["峰值升高", "大幅瞬态"],
        "p2p_high": ["峰峰值升高", "幅值范围较大"],
        "kurtosis_high": ["峭度升高", "脉冲性增强"],
        "impulsive_event": ["局部冲击", "尖峰", "冲击簇"],
        "periodic_pattern": ["重复冲击", "重复模式"],
        "amplitude_modulation": ["幅值调制", "包络起伏"],
        "nonstationarity": ["非平稳", "局部能量变化"],
        "stable_low_energy": ["低能量", "平稳低幅"],
        "weak_time_domain_evidence": ["未呈现单一强判据", "时域证据较弱"],
    },
    "phenomenon": {
        "stable_vibration": ["平稳振动", "无明显局部冲击"],
        "fixed_localized_impact": ["固定位置局部冲击", "固定位置接触冲击"],
        "extended_fixed_impact": ["固定位置持续强冲击", "宽区固定冲击"],
        "crack_induced_impact": ["裂纹接触冲击", "裂纹开合冲击", "局部刚度突变"],
        "distributed_moving_impacts": ["移动多点冲击", "滚动体多点冲击"],
        "moving_contact_impact": ["移动接触冲击", "冲击幅值调制"],
        "cage_instability": ["保持架不稳定", "间歇碰摩", "滑移碰撞"],
    },
    "mechanism": {
        "healthy_contact": ["正常滚动接触", "健康接触机理"],
        "localized_outer_race_contact": ["外圈局部接触刚度突变", "固定位置局部缺陷接触"],
        "extended_outer_race_material_loss": ["外圈大范围材料缺失", "固定圈宽区剥落接触"],
        "outer_race_crack": ["外圈裂纹", "裂纹引起的局部刚度变化"],
        "rolling_element_distributed_pitting": ["滚动体多点材料缺失", "滚动体多点点蚀接触"],
        "rolling_element_localized_pitting": ["滚动体单点材料缺失", "滚动体局部点蚀接触"],
        "rolling_element_material_loss": ["滚动体局部剥落", "随滚动体移动的剥落缺陷接触"],
        "cage_fracture_interaction": ["保持架断裂", "保持架约束失效与滚动体运动异常"],
    },
}

EDGE_PRIORS = {
    "stable_low_energy": ["stable_vibration"],
    "rms_high": ["fixed_localized_impact", "extended_fixed_impact", "crack_induced_impact", "distributed_moving_impacts", "moving_contact_impact", "cage_instability"],
    "peak_high": ["fixed_localized_impact", "extended_fixed_impact", "crack_induced_impact", "distributed_moving_impacts", "moving_contact_impact", "cage_instability"],
    "p2p_high": ["fixed_localized_impact", "extended_fixed_impact", "crack_induced_impact", "distributed_moving_impacts", "moving_contact_impact", "cage_instability"],
    "kurtosis_high": ["fixed_localized_impact", "crack_induced_impact", "distributed_moving_impacts", "moving_contact_impact", "cage_instability"],
    "impulsive_event": ["fixed_localized_impact", "extended_fixed_impact", "crack_induced_impact", "distributed_moving_impacts", "moving_contact_impact", "cage_instability"],
    "periodic_pattern": ["fixed_localized_impact", "extended_fixed_impact", "distributed_moving_impacts", "moving_contact_impact", "cage_instability"],
    "amplitude_modulation": ["distributed_moving_impacts", "moving_contact_impact", "cage_instability"],
    "nonstationarity": ["crack_induced_impact", "distributed_moving_impacts", "moving_contact_impact", "cage_instability"],
    "weak_time_domain_evidence": list(ONTOLOGY["phenomenon"]),
    "stable_vibration": ["healthy_contact"],
    "fixed_localized_impact": ["localized_outer_race_contact"],
    "extended_fixed_impact": ["extended_outer_race_material_loss"],
    "crack_induced_impact": ["outer_race_crack"],
    "distributed_moving_impacts": ["rolling_element_distributed_pitting"],
    "moving_contact_impact": ["rolling_element_localized_pitting", "rolling_element_material_loss"],
    "cage_instability": ["cage_fracture_interaction"],
}

MASK_TERMS = [x for pair in FAULTS for x in pair]


def state_dir(code, condition):
    return RAW_DATA_ROOT / f"Sen-{code}-{condition}-L3-P1"


def csv_path(code, condition, capture):
    return state_dir(code, condition) / f"Sen-{code}-{condition}-L3-P1-{capture}.CSV"


def processed_path(code, name, condition, split, repeat="R01"):
    return DATA_ROOT / code / f"{code}{condition}L3P1{repeat}" / "zd" / f"{split}.pkl"
