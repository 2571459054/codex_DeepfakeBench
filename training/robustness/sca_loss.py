import torch.nn.functional as F

try:
    from training.robustness.feature_utils import pool_feature
except ImportError:
    from feature_utils import pool_feature


def compute_sca_loss(student_feat, teacher_feat, normalize=True):
    """Compute SCA loss on clean student/teacher features.

    Formula:
        0.5 * mean((normalize(student_feat) - normalize(teacher_feat)) ** 2)
    """
    student_feat = pool_feature(student_feat)
    teacher_feat = pool_feature(teacher_feat)

    if normalize:
        student_feat = F.normalize(student_feat, dim=1)
        teacher_feat = F.normalize(teacher_feat, dim=1)

    return 0.5 * F.mse_loss(student_feat, teacher_feat, reduction='mean')

