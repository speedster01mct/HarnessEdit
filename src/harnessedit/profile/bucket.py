from __future__ import annotations

from harnessedit.schemas import ProfileBuckets, TaskProfile


class ProfileBucketizer:
    """Project a validated compact profile into the three supported bucket keys."""

    def bucketize(self, task_profile: TaskProfile) -> ProfileBuckets:
        family = task_profile.task_family
        operation = task_profile.operation_group
        return ProfileBuckets(
            family_operation=f"family_operation.{family}.{operation}",
            family=f"family.{family}",
            global_key="global.*",
        )
