"""Verify saved split integrity, metrics and all three UI flows."""
import json
import pandas as pd
from sklearn.metrics import f1_score, accuracy_score
from streamlit.testing.v1 import AppTest
from core import ART, ROOT

def main():
    split=pd.read_csv(ART/'split.csv')
    assert split.groupby('group').split.nunique().max()==1,'Duplicate group leakage'
    assert split.id.nunique()==len(split),'Duplicate sample IDs'
    assert set(split.split)=={'train','validation','test'}
    predictions=pd.read_csv(ART/'predictions.csv')
    assert set(predictions.id)==set(split.loc[split.split=='test','id'])
    results=json.loads((ART/'results.json').read_text())
    pairs=[('Logistic Regression','lr'),('Linear SVM','svm')]
    if 'DistilBERT' in results:
        import hashlib
        assert results['DistilBERT']['split_sha256']==hashlib.sha256((ART/'split.csv').read_bytes()).hexdigest()
        pairs.append(('DistilBERT','distilbert'))
    for name,key in pairs:
        assert abs(f1_score(predictions.label,predictions[key+'_pred'])-results[name]['f1'])<1e-12
        assert abs(accuracy_score(predictions.label,predictions[key+'_pred'])-results[name]['accuracy'])<1e-12
    feature_path=ART/'feature_analysis.json'
    if feature_path.exists():
        features=json.loads(feature_path.read_text(encoding='utf-8'))
        assert features['train_samples']==int((split.split=='train').sum())
        assert features['validation_samples']==int((split.split=='validation').sum())
        for name,_ in pairs[:2]:
            row=features['models'][name]
            assert row['C']==results[name]['best_C']
            assert abs(row['unigram_bigram']['validation_f1']-results[name]['validation_f1'])<1e-12
            assert abs(row['delta_f1_percentage_points']-
                       (row['unigram_bigram']['validation_f1']-row['unigram']['validation_f1'])*100)<1e-12
            assert row['unigram']['feature_count']<=row['unigram_bigram']['feature_count']
    analysis_path=ART/'error_analysis.json'
    if analysis_path.exists():
        analysis=json.loads(analysis_path.read_text(encoding='utf-8'))
        wrong=predictions[[f'{key}_pred' for _,key in pairs]].ne(predictions.label,axis=0)
        error_ids=set(predictions.loc[wrong.any(axis=1),'id'])
        assert analysis['sample_count']==len(predictions)
        assert analysis['any_model_errors']==len(error_ids)
        assert set(case['id'] for case in analysis['cases'])==error_ids
        assert sum(item['count'] for item in analysis['patterns'])==len(error_ids)
        for _,key in pairs:
            assert sum(analysis['model_errors'][key].values())==int(wrong[f'{key}_pred'].sum())
        indexed=predictions.set_index('id')
        for case in analysis['cases']:
            row=indexed.loc[case['id']]
            assert case['wrong_models']==[key for _,key in pairs if row[f'{key}_pred']!=row.label]
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
    assert not app.exception,app.exception
    app.button[0].click().run()
    app.button[2].click().run(timeout=30)
    assert not app.exception,app.exception
    assert any('疑似钓鱼邮件' in m.value for m in app.markdown),'Demo prediction missing'
    if 'DistilBERT' in results:
        app.selectbox[0].select('DistilBERT').run()
        app.button[2].click().run(timeout=60)
        assert not app.exception,app.exception
        assert not app.error,'Transformer UI inference failed'
        assert any('模型：DistilBERT' in m.value for m in app.markdown),'Transformer result missing'
    for page in ['实验看板','错误案例']:
        app.radio[0].set_value(page).run(timeout=30)
        assert not app.exception,app.exception
        if page=='实验看板' and (ART/'benchmark.json').exists():
            assert any(heading.value=='统一推理效率' for heading in app.subheader)
            assert not any('尚无与当前测试集匹配的统一评测结果' in item.value for item in app.info)
        if page=='实验看板' and feature_path.exists():
            assert any(heading.value=='TF-IDF 特征对照' for heading in app.subheader)
            assert not any('特征对照尚未生成或已过期' in item.value for item in app.info)
            app.selectbox[2].select('Linear SVM').run(timeout=30)
            app.selectbox[3].select('仅 unigram').run(timeout=30)
            assert not app.exception,app.exception
        if page=='错误案例' and analysis_path.exists():
            assert not any('错误分析尚未生成或已过期' in item.value for item in app.info)
        if 'DistilBERT' in results:
            app.selectbox[0].select('DistilBERT').run(timeout=30)
            assert not app.exception,app.exception
            if page=='实验看板':
                assert app.metric[0].value==f"{results['DistilBERT']['accuracy']:.2%}"
            else:
                assert any(item.label.startswith('样本 ') for item in app.expander),'DistilBERT error cases not displayed'
                if analysis_path.exists():
                    app.selectbox[1].select('三模型均错').run(timeout=30)
                    assert not app.exception,app.exception
                    expected=next(item['count'] for item in analysis['patterns'] if item['wrong_models']==3)
                    assert sum(item.label.startswith('样本 ') for item in app.expander)==expected
    print('PASS: group isolation, sample IDs, saved metrics, prediction, dashboard, error cases')

if __name__=='__main__': main()
