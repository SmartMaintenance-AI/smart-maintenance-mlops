from typing import Literal
from pydantic import BaseModel, Field


class MaintenanceInput(BaseModel):

    type: Literal["L", "M", "H"]

    air_temperature: float = Field(gt=0)

    process_temperature: float = Field(gt=0)

    rotational_speed: int = Field(gt=0)

    torque: float = Field(ge=0)

    tool_wear: int = Field(ge=0)


class MaintenanceOutput(BaseModel):

    prediction: Literal[0, 1]

    probability: float = Field(ge=0, le=1)

    message: str