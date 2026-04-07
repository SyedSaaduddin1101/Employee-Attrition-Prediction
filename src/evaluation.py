from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import shap

def evaluate(model, X_val, y_val, feature_names):
    y_pred = model.predict(X_val)
    y_proba = model.predict_proba(X_val)[:, 1]
    
    print("Classification Report:")
    print(classification_report(y_val, y_pred, target_names=['Stay', 'Leave']))
    
    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, y_pred))
    
    auc = roc_auc_score(y_val, y_proba)
    print(f"\nROC AUC: {auc:.3f}")
    
    # ROC curve
    fpr, tpr, _ = roc_curve(y_val, y_proba)
    plt.figure()
    plt.plot(fpr, tpr, label=f'XGBoost (AUC={auc:.3f})')
    plt.plot([0,1],[0,1],'k--')
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve')
    plt.legend()
    plt.savefig('models/roc_curve.png')
    plt.show()
    
    # SHAP summary
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_val)
    shap.summary_plot(shap_values, X_val, feature_names=feature_names, show=False)
    plt.savefig('models/shap_summary.png', bbox_inches='tight')
    plt.show()
    
    return auc