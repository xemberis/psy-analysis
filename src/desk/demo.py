"""A deterministic two-study example. Does not load or contact any outside source."""

import random

import pandas as pd


def example(svc):
    gen = random.Random(27)
    p = svc.store.create_project("示例 · 学习压力与睡眠")
    pid, sid = p["id"], p["active_study_id"]
    rows = []
    for i in range(1, 81):
        x = gen.randint(12, 38)
        rows.append(
            [
                f"S{i:03d}",
                x,
                round(9.5 - x * 0.1 + gen.gauss(0, 0.9), 2),
                "低年级" if i % 2 else "高年级",
                gen.randint(40, 400),
                *(gen.randint(1, 7) for _ in range(6)),
            ]
        )
    survey = pd.DataFrame(
        rows,
        columns=[
            "编号",
            "压力得分",
            "睡眠时长",
            "年级",
            "用时",
            *[f"Q{i}" for i in range(1, 7)],
        ],
    )
    p = svc.add_data(
        pid, p["revision"], sid, "压力与睡眠 · 模拟问卷", survey, {"synthetic": True}
    )
    p = svc.add_study(pid, p["revision"], "研究二 · 行为实验")
    experiment = pd.DataFrame(
        [
            [f"P{i:02d}", gen.randint(390, 650), gen.randint(480, 780)]
            for i in range(1, 33)
        ],
        columns=["编号", "一致条件_ms", "冲突条件_ms"],
    )
    p = svc.add_data(
        pid,
        p["revision"],
        p["active_study_id"],
        "模拟实验",
        experiment,
        {"synthetic": True},
    )
    p["studies"][0]["name"] = "研究一 · 问卷"
    p["active_study_id"] = sid
    p["synthetic"] = True
    return svc.store.save(p)
