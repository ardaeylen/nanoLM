from dataclasses import dataclass, field
from typing import Optional
from enum import Enum
import time
import math
from torch import Generator

SAMPLER_TEMP_MAX = 2.0
SAMPLER_TEMP_MIN = 0.0

@dataclass
class SamplingParams:
    top_p: float = 1.0
    top_k: int = -1
    temperature: float = 0.0
    max_tokens: Optional[int] = None
    seed: Optional[int] = None

    def __post_init__(self) -> None:
        if math.isnan(self.temperature) or self.temperature < SAMPLER_TEMP_MIN or self.temperature > SAMPLER_TEMP_MAX:
            raise ValueError(f"temperature must be in between {SAMPLER_TEMP_MIN} <= temp <= {SAMPLER_TEMP_MAX}, got {self.temperature}")

        if math.isnan(self.top_p) or not (0.0 < self.top_p <= 1.0):
            raise ValueError(f"top_p must be in (0.0, 1.0], got {self.top_p}")

        if self.top_k != -1 and self.top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {self.top_k}")
        
class RequestStatus(Enum):
    WAITING = 1
    RUNNING = 2
    FINISHED = 3
    PREEMPTED = 4

class FinishReason(Enum):
    MAX_TOKENS = 1
    EOS = 2
    STOP_TOKEN = 3
    LENGTH_LIMIT = 4
    ABORTED = 5

@dataclass
class InferRequest:
    request_id: str  
    prompt_token_ids: list[int]
    generated_token_ids: list[int] = field(default_factory = list)
    num_computed_tokens: int = 0
    randomness_generator: Optional[Generator] = None
    arrival_time: int = field(default_factory = time.perf_counter_ns)
    first_token_time: Optional[int] = None
    finish_time: Optional[int] = None
    sampling_params: SamplingParams = field(default_factory = SamplingParams)
    status: RequestStatus = RequestStatus.WAITING
    finish_reason: Optional[FinishReason] = None