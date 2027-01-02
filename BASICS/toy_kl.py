import torch
import torch.nn.functional as F

# Scores for 4 possible next words: "48", "72", "24", "cat"
teacher_logits = torch.tensor([4.0, 2.0, 1.0, 0.5])

for T in [1.0, 2.0, 4.0]:
    p = torch.softmax(teacher_logits / T, dim=-1)
    print(T, [round(x, 3) for x in p.tolist()])

    student_logits = torch.tensor([3.0, 2.5, 0.5, 0.2])


def kl_divergence(teacher, student, T):
    log_p = F.log_softmax(teacher / T, dim=-1)
    log_q = F.log_softmax(student / T, dim=-1)
    p = log_p.exp()
    return (p * (log_p - log_q)).sum(dim=-1)


T = 2.0
mine = kl_divergence(teacher_logits, student_logits, T)
ref = F.kl_div(
    F.log_softmax(student_logits / T, dim=-1),
    F.log_softmax(teacher_logits / T, dim=-1),
    log_target=True,
    reduction="sum",
)

print(f"my KL      = {mine.item():.6f}")
print(f"PyTorch KL = {ref.item():.6f}")
