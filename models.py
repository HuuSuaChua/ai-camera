from sqlalchemy import (
    Column,
    Integer,
    String,
    Float,
    DateTime
)

from datetime import datetime

from database import Base


# ==========================================================
# FALL EVENT
# ==========================================================

class FallEventModel(Base):

    __tablename__ = "fall_events"


    # ======================================================
    # ID
    # ======================================================

    id = Column(
        Integer,
        primary_key=True,
        index=True
    )


    # ======================================================
    # EVENT
    # ======================================================

    event = Column(
        String,
        nullable=False,
        default="fall"
    )


    # ======================================================
    # PERSON ID
    # ======================================================

    person_id = Column(
        Integer,
        nullable=False
    )


    # ======================================================
    # FALL SCORE
    # ======================================================

    score = Column(
        Float,
        nullable=False
    )


    # ======================================================
    # TIMESTAMP
    # ======================================================

    timestamp = Column(
        DateTime,
        nullable=False,
        default=datetime.now
    )


    # ======================================================
    # IMAGE
    # ======================================================

    image = Column(
        String,
        nullable=True
    )


    # ======================================================
    # CAMERA ID
    # ======================================================

    camera_id = Column(
        String,
        nullable=False,
        default="CAM-01"
    )