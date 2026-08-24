"""Pydantic schemas for API response validation."""

from pydantic import BaseModel, ConfigDict, Field


class PostItemDTO(BaseModel):
    """Schema representing a Post item."""

    model_config = ConfigDict(extra="ignore", populate_by_name=True)

    id: int = Field(description="Unique post identifier")
    title: str = Field(description="Post title")
    body: str = Field(description="Post body content")
    userId: int = Field(description="Author user identifier")


class CreatePostRequest(BaseModel):
    """Payload schema for creating a post."""

    model_config = ConfigDict(populate_by_name=True)

    title: str
    body: str
    userId: int = Field(description="Author user identifier")
