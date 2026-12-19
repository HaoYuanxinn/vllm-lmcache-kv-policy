"""Self-authored Chinese synthetic documents, split on token IDs, never characters."""

import hashlib
import json
import random
from dataclasses import dataclass
from pathlib import Path

CHUNK = 256
KV_BYTES = 2 * 28 * 4 * 128 * 2
TOPICS = [
    ("图像检索", "缩略图", "批处理队列"),
    ("水文观测", "测站读数", "入库任务"),
    ("发票归档", "索引文件", "校验程序"),
    ("物流调度", "分拣记录", "配送路线"),
    ("课程平台", "选课记录", "查询服务"),
    ("仓储管理", "盘点结果", "补货计划"),
    ("天气预报", "格点数据", "预报服务"),
    ("视频分析", "关键帧", "采样线程"),
]
QUESTIONS = [
    "甲：请复述第一节定义的统计口径，说明如何从日志中找出遗漏的样本。",
    "乙：这份说明的主题是什么？请用一句话概括并说明一个可验证的例子。",
    "丙：请比较两种采样周期的利弊，解释设备繁忙时如何核对测量结果。",
    "丁：本次检查发现了什么？请列出影响响应时间的可能因素以及复查步骤。",
]


def prefix_length(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
    )


def ids_digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class Pair:
    doc: str
    a: list[int]
    b: list[int]
    prefix: int

    def __post_init__(self):
        if self.prefix != prefix_length(self.a, self.b):
            raise ValueError("Shared prefix changed after tokenization")
        if not 0 < self.prefix < min(len(self.a), len(self.b)):
            raise ValueError("Expected a prefix and a nonempty question")


class Corpus:
    def __init__(self, encode):
        self.encode = encode
        self.docs = {}
        self.questions = {}

    @classmethod
    def from_dir(cls, directory):
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(Path(directory) / "tokenizer.json"))
        return cls(lambda s: tokenizer.encode(s, add_special_tokens=False).ids)

    def document(self, key, length):
        if not 1 <= length <= 9088:
            raise ValueError("Invalid document length")
        if key in self.docs and len(self.docs[key]) >= length:
            return self.docs[key][:length]
        rand = random.Random(key)
        topic, obj, worker = rand.choice(TOPICS)
        uid = hashlib.sha256(key.encode()).hexdigest()[:16]
        heading = f"{uid} {topic}系统运维记录\n第一节　统计范围包括全部进入{worker}的请求，单独记录超时。\n"
        parts = [heading]
        for i in range(1, 141):
            n = rand.randint(1000, 9999)
            bad = rand.randrange(1, 15)
            delay = rand.randint(2, 65)
            parts.append(
                f"第{i}次抽查在{rand.randrange(24):02d}时进行。工作人员核对了{n}条{obj}，"
                f"其中{bad}条需要复查。{worker}每隔{delay}秒采样一次。"
                f"记录中保留了设备编号、起止时间和原因。后续根据{topic}的业务高峰调整采样周期。\n"
            )
        ids = self.encode("".join(parts))
        if len(ids) < length:
            raise ValueError("Synthetic document is too short for this tokenizer")
        self.docs[key] = ids
        return ids[:length]

    def question(self, variant, length=32):
        if not 1 <= length <= 128:
            raise ValueError("Bad question length")
        k = (variant, length)
        if k not in self.questions:
            q = QUESTIONS[variant % len(QUESTIONS)]
            self.questions[k] = self.encode(
                q[0] + str(variant) + q[1:] + "请直接根据记录作答，给出依据。" * 13
            )[:length]
            if len(self.questions[k]) != length:
                raise ValueError("Question length changed")
        return list(self.questions[k])

    def pair(self, key, length, question=1):
        prefix = self.document(key, length)
        return Pair(key, prefix + self.question(0), prefix + self.question(question), length)


def paired_cases(seed, lengths=(256, 1024, 4096, 8192), repeats=10):
    if repeats < 1 or len(set(lengths)) != len(lengths):
        raise ValueError("Bad matrix")
    rand = random.Random(seed)
    cases = []
    for rep in range(repeats):
        order = list(lengths)
        rand.shuffle(order)
        cases.extend((f"s{seed}-r{rep}-d{n}", n) for n in order)
    return cases
