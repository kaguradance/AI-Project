# best_acc = 0
# best_config = None
# best_model = None

# for C in [0.5, 1.0, 1.5, 2.0]:
#     svm = LinearSVC(C=C, class_weight="balanced")
#     lr  = LogisticRegression(max_iter=1000, class_weight="balanced")
#     nb = MultinomialNB()
#     mlp = MLPClassifier(hidden_layer_sizes=(256, 128), activation="relu", solver="adam", max_iter=20, random_state=42)

#     model = VotingClassifier(
#         estimators=[("svm", svm), ("lr", lr), ("ann", mlp)],
#         voting="hard"
#     )

#     model.fit(X_train, y_train)
#     acc = accuracy_score(y_test, model.predict(X_test))
#     print(f"C={C} -> accuracy={acc:.4f}")

#     if acc > best_acc:
#         best_acc = acc
#         best_config = C
#         best_model = model

# print(best_acc, best_config)
# y_pred = best_model.predict(X_test)
# print("\nAccuracy:", accuracy_score(y_test, y_pred))
# print(classification_report(y_test, y_pred))

# model
# svm = LinearSVC(C=1.5, class_weight="balanced")
# lr = LogisticRegression(max_iter=1000, class_weight="balanced")
# mlp = MLPClassifier(
#     hidden_layer_sizes=(256, 128), 
#     activation="relu", 
#     solver="adam", 
#     max_iter=20, 
#     random_state=42
#     )

# model = VotingClassifier(
#     estimators=[
#         ("svm", svm),
#         ("lr", lr),
#         ("mlp", mlp)
#     ],
#     voting="hard"
# )

# model.fit(X_train, y_train)