
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from train import (
    distillation_loss,
    train_student_step,
    create_optimizer
)


# 1. Dummy Teacher Model
class DummyTeacher(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Linear(4, 768)
        self.classifier = nn.Linear(768, 2)

    def forward(self, x):
        features = self.encoder(x)
        logits = self.classifier(features)

        return logits, features


# 2. Dummy Student Model
class DummyStudent(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Linear(8, 768)
        self.classifier = nn.Linear(768, 2)

    def forward(self, x, mask):
        combined = torch.cat([x, mask], dim=1)

        features = self.encoder(combined)
        logits = self.classifier(features)

        return logits, features


# 3. Initialize Models
teacher = DummyTeacher()
student = DummyStudent()

teacher.eval()

optimizer = create_optimizer(student)

# 4. Generate Synthetic Batch
batch_size = 8

batch = {
    "x_full": torch.randn(batch_size, 4),
    "x_missing": torch.randn(batch_size, 4),
    "mask": torch.tensor([
        [1, 1, 0, 1],
        [1, 1, 0, 1],
        [1, 1, 0, 1],
        [1, 1, 0, 1],
        [1, 1, 0, 1],
        [1, 1, 0, 1],
        [1, 1, 0, 1],
        [1, 1, 0, 1],
    ], dtype=torch.float32),
    "y": torch.randint(0, 2, (batch_size,))
}

# 5. Check Distillation Loss
with torch.no_grad():
    t_logits, t_features = teacher(batch["x_full"])

s_logits, s_features = student(
    batch["x_missing"],
    batch["mask"]
)

loss = distillation_loss(
    s_logits,
    t_logits,
    s_features,
    t_features,
    batch["y"]
)

print("Initial loss:", loss.item())


# 6. Check Whether Student Parameters Update
before = student.encoder.weight.detach().clone()

step_loss = train_student_step(
    batch,
    student,
    teacher,
    optimizer,
    device="cpu"
)

after = student.encoder.weight.detach()

print("Training step loss:", step_loss)

if not torch.equal(before, after):
    print("SUCCESS: Student parameters updated!")
else:
    print("WARNING: Student parameters did not update.")


# 7. Test Multiple Training Steps
for epoch in range(5):
    loss = train_student_step(
        batch,
        student,
        teacher,
        optimizer,
        device="cpu"
    )

    print(f"Epoch {epoch + 1}: {loss}")

print("\nAll tests completed!")

epochs = [1, 2, 3, 4, 5]

losses = [
    0.619301,
    0.606388,
    0.594480,
    0.583590,
    0.573723
]

plt.figure(figsize=(8, 5))

plt.plot(
    epochs,
    losses,
    marker="o",
    linewidth=2,
    label="Training Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Student Training Loss Curve")
plt.xticks(epochs)
plt.grid(True)
plt.legend()

plt.tight_layout()
plt.savefig("training_loss_curve.png", dpi=300)
plt.show()