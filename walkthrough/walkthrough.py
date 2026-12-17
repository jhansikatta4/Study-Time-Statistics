"""Reproduction of the numerical walkthrough using the assignment's sample inputs."""
import numpy as np

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

print("Study hours:", study_hours.tolist())
print("Quiz marks:", quiz_marks.tolist())
print("Mean study hours:", round(float(np.mean(study_hours)), 4))
print("Median study hours:", round(float(np.median(study_hours)), 4))
print("Population variance:", round(float(np.var(study_hours, ddof=0)), 4))
print("Dot product of [1,2,3] and [4,5,6]:", int(np.dot([1, 2, 3], [4, 5, 6])))
print("Correlation:", round(float(np.corrcoef(study_hours, quiz_marks)[0, 1]), 6))
