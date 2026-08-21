from sqlalchemy import Column, Integer, String, Text, DateTime
from datetime import datetime

from database import Base


class Person(Base):
    __tablename__ = "persons"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(255), nullable=False)
    image_path = Column(String(500), nullable=False)
    face_encoding = Column(Text, nullable=False)
    created_at = Column(DateTime, default=datetime.utcnow)
