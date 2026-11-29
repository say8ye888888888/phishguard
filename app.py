import hashlib, json, re, time, os
from pathlib import Path
os.environ.setdefault('HF_HOME',str(Path(__file__).resolve().parent/'.cache'/'huggingface'))
import joblib
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from core import ART
from stats import bootstrap_f1, mcnemar

st.set_page_config(page_title='PhishGuard | Email Intelligence',page_icon='🛡️',layout='wide')
st.markdown('''<style>
.stApp{background:#f5f7fb;color:#18243b} .block-container{max-width:1240px;padding-top:2rem}
h1,h2,h3{letter-spacing:-.025em} [data-testid="stMetric"]{background:white;border:1px solid #e5eaf2;border-radius:16px;padding:20px}
[data-testid="stSidebar"]{background:#10223c} [data-testid="stSidebar"] *{color:#e7efff}
.hero{background:linear-gradient(115deg,#10223c,#214f83);border-radius:22px;padding:32px 38px;color:white;margin-bottom:24px}
.hero h1{color:white;margin:8px 0}.hero p{color:#c3d5ec;margin-bottom:0}.eyebrow{font-size:12px;letter-spacing:3px;color:#8fc8ff}
.verdict{border-radius:18px;padding:25px;background:#fff;border:1px solid #e4eaf2;margin-bottom:16px}
.stButton>button[kind="primary"]{background:#2364dc;border:0;border-radius:10px}
</style>''',unsafe_allow_html=True)

@st.cache_resource
def load_model(key): return joblib.load(ART/f'{key}.joblib')

def read_json(name):
    p=ART/name
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else {}

@st.cache_data(show_spinner=False)
def model_fingerprint(path,size,mtime_ns):
    with path.open('rb') as model_file:
        return {'size':size,'sha256':hashlib.file_digest(model_file,'sha256').hexdigest()}

@st.cache_data(show_spinner=False)
def file_sha256(path,size,mtime_ns):
    with open(path,'rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def sha256_of(path):
    stat=Path(path).stat()
    return file_sha256(str(path),stat.st_size,stat.st_mtime_ns)

@st.cache_data(show_spinner=False)
def load_predictions(path,size,mtime_ns):
    return pd.read_csv(path)

def batch_predict(key,texts):
    if key!='distilbert':
        return [int(value) for value in load_model(key).predict(texts)]
    import torch
    tokenizer,model=load_transformer((ART/'distilbert/model.safetensors').stat().st_mtime_ns)
    max_length=read_json('transformer_config.json').get('max_length',256)
    predictions=[]
    with torch.inference_mode():
        for start in range(0,len(texts),32):
            inputs=tokenizer(texts[start:start+32],return_tensors='pt',truncation=True,max_length=max_length,padding=True)
            predictions.extend(int(value) for value in model(**inputs).logits.argmax(-1).tolist())
    return predictions

@st.cache_resource
def load_transformer(model_version):
    import torch
    torch.set_num_threads(4)
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    return AutoTokenizer.from_pretrained(ART/'distilbert',local_files_only=True),AutoModelForSequenceClassification.from_pretrained(ART/'distilbert',local_files_only=True).eval()

def predict_one(key,text):
    t=time.perf_counter()
    if key=='distilbert':
        import torch
        tokenizer,model=load_transformer((ART/'distilbert/model.safetensors').stat().st_mtime_ns)
        config=read_json('transformer_config.json')
        inputs=tokenizer(text,return_tensors='pt',truncation=True,max_length=config.get('max_length',256))
        with torch.inference_mode(): pred=int(model(**inputs).logits.argmax(-1).item())
    else: pred=int(load_model(key).predict([text])[0])
    return pred,(time.perf_counter()-t)*1000

with st.sidebar:
    st.markdown('## 🛡️ PhishGuard')
    st.caption('NLP · EMAIL INTELLIGENCE')
    page=st.radio('工作空间',['邮件检测','实验看板','错误案例'],label_visibility='collapsed',key='page_nav')
    st.divider()
    st.caption('英文邮件 · 二分类\n\n预测基于邮件文本，不能验证发件人身份或链接安全性。')
    progress=read_json('transformer-run/progress.json')
    if progress and progress.get('total_steps') and not (ART/'distilbert/config.json').exists():
        st.divider()
        st.caption('DistilBERT 正在训练')
        st.progress(min(progress.get('step',0)/progress['total_steps'],1.0))
        st.caption(f"{progress.get('step',0)} / {progress['total_steps']} 步；切换页面可刷新。")

st.markdown('<div class="hero"><div class="eyebrow">PHISHGUARD / NLP LAB</div><h1>让可疑邮件，更容易被识别。</h1><p>传统机器学习与 Transformer 的邮件文本检测实验平台</p></div>',unsafe_allow_html=True)
results=read_json('results.json')
available={n:k for n,k in [('Logistic Regression','lr'),('Linear SVM','svm')] if (ART/f'{k}.joblib').exists()}
if (ART/'distilbert/config.json').exists() and 'DistilBERT' in results: available['DistilBERT']='distilbert'

if page=='邮件检测':
    left,right=st.columns([1.35,1],gap='large')
    with left:
        st.subheader('分析一封邮件')
        st.caption('粘贴英文邮件正文；示例仅供交互演示，不计入测试指标。')
        a,b=st.columns(2)
        if a.button('填入可疑示例',width='stretch',key='fill_phishing'):
            st.session_state.email='Subject: Urgent account verification\nYour account will be suspended within 24 hours. Verify your password immediately at https://account-check.example/login to avoid losing access.'
        if b.button('填入正常示例',width='stretch',key='fill_safe'):
            st.session_state.email='Subject: Project meeting\nHi team, our project meeting is scheduled for Thursday at 2 PM in room 301. Please bring your notes. Thanks, Alex.'
        text=st.text_area('邮件内容',height=270,key='email',placeholder='Subject: ...\nPaste the email body here...')
        if available:
            selected=read_json('selected.json').get('name')
            names=list(available)
            model_name=st.selectbox('检测模型',names,index=names.index(selected) if selected in names else 0,key='detect_model')
            run=st.button('开始分析 →',type='primary',width='stretch',disabled=not text.strip(),key='detect_run')
            with st.expander('批量检测 CSV'):
                st.caption('上传至少包含一列邮件正文的 CSV，使用上面选择的模型批量打分；最多处理 2,000 行，结果可下载。文件仅在本次会话的内存中处理。')
                upload=st.file_uploader('选择 CSV 文件',type=['csv'],key='batch_file')
                if upload is not None:
                    try:
                        batch=pd.read_csv(upload)
                    except Exception as exc:
                        st.error(f'无法读取 CSV：{exc}')
                    else:
                        if not len(batch):
                            st.info('CSV 中没有数据行。')
                        else:
                            column=st.selectbox('邮件正文列',[str(name) for name in batch.columns],key='batch_column')
                            if st.button('批量分析',key='batch_run'):
                                texts=batch[column].astype(str).head(2000).tolist()
                                with st.spinner('正在批量分析…'):
                                    predictions=batch_predict(available[model_name],texts)
                                output=batch.head(len(texts)).reset_index(drop=True)
                                output['prediction']=['疑似钓鱼邮件' if value else '正常邮件' for value in predictions]
                                st.dataframe(output.head(50),width='stretch',hide_index=True)
                                st.caption(f'共 {len(texts)} 行，表内仅展示前 50 行；下载文件包含全部结果。')
                                st.download_button('下载预测结果 CSV',output.to_csv(index=False),file_name='phishguard_predictions.csv',mime='text/csv',key='batch_download')
        else:
            st.info('模型尚未训练。请先在项目目录运行 python train.py。')
            run=False
    with right:
        st.subheader('检测结果')
        if run:
            if len(text)>200000: st.error('邮件过长，请限制在 200,000 字符以内。')
            else:
                try:
                    with st.spinner('正在分析邮件…'): pred,ms=predict_one(available[model_name],text)
                    color='#c24136' if pred else '#128267'
                    label='疑似钓鱼邮件' if pred else '预测为正常邮件'
                    st.markdown(f'<div class="verdict"><span style="color:{color};font-size:28px;font-weight:700">{label}</span><p>模型：{model_name}</p></div>',unsafe_allow_html=True)
                    st.metric('本次响应耗时',f'{ms:.0f} ms')
                    st.caption('包含首次模型加载；不与实验看板的批处理耗时直接比较。')
                    urls=re.findall(r'https?://[^\s<>]+',text)
                    words=[w for w in ['urgent','password','verify','suspended','immediately','payment'] if re.search(r'\b'+w+r'\b',text,re.I)]
                    st.markdown('**文本辅助线索**')
                    st.write(f'链接数量：{len(urls)}')
                    st.write('提示词：'+(', '.join(words) if words else '未发现预设提示词'))
                    st.caption('规则提示仅辅助阅读，不是模型判断原因。链接不会被访问。')
                    if not re.search('[a-zA-Z]',text): st.warning('当前模型针对英文训练，此输入可能超出适用范围。')
                except Exception as exc:
                    st.error(f'模型加载或推理失败：{exc}')
                    if 'DLL' in str(exc) or 'torch' in str(exc):
                        st.info('请关闭旧的服务窗口，双击项目中的「启动界面.bat」后重新打开页面。该脚本使用已修复的项目独立环境。')
        else:
            st.markdown('<div class="verdict"><h3>等待分析</h3><p>输入邮件后，查看预测结果和辅助线索。</p></div>',unsafe_allow_html=True)
            st.caption('不会把分类分数伪装为经过校准的概率。')

elif page=='实验看板':
    st.subheader('模型表现，一目了然')
    if not results: st.info('等待真实实验结果。运行 python train.py 后自动显示。')
    else:
        rows=pd.DataFrame([dict(model=n,**{k:v for k,v in r.items() if k in ['accuracy','precision','recall','f1','ap','fpr','validation_f1']}) for n,r in results.items()])
        selection=read_json('selected.json').get('name',rows.model.iloc[0])
        st.caption(f'部署模型按验证集 F1 选择：{selection}。以下为固定测试集结果，每个模型使用 {next(iter(results.values()))["test_samples"]:,} 条测试邮件。')
        names=list(results)
        view_name=st.selectbox('查看模型指标',names,index=names.index(selection) if selection in names else 0,key='metric_model')
        chosen=results[view_name]
        metric_items=[('Accuracy','accuracy'),('Phishing F1','f1'),('Precision','precision'),('Recall','recall')]
        for row in (metric_items[:2],metric_items[2:]):
            for col,(title,key) in zip(st.columns(2),row):
                col.metric(title,f'{chosen[key]:.2%}')
        st.dataframe(rows.set_index('model').round(4),width='stretch')
        a,b=st.columns(2)
        with a:
            fig=px.bar(rows.melt(id_vars='model',value_vars=['precision','recall','f1']),x='model',y='value',color='variable',barmode='group',color_discrete_sequence=['#2364dc','#28a88b','#9a78d0'],title='Precision / Recall / F1')
            fig.update_yaxes(range=[0,1]); st.plotly_chart(fig,width='stretch')
        with b:
            name=st.selectbox('混淆矩阵模型',names,index=names.index(view_name),key='matrix_model')
            fig=px.imshow(results[name]['matrix'],x=['预测正常','预测钓鱼'],y=['实际正常','实际钓鱼'],text_auto=True,color_continuous_scale='Blues',title='Confusion matrix')
            st.plotly_chart(fig,width='stretch')
        fig=go.Figure()
        for name,r in results.items(): fig.add_trace(go.Scatter(x=r['pr_recall'],y=r['pr_precision'],name=name,mode='lines'))
        fig.update_layout(title='Precision–Recall',xaxis_title='Recall',yaxis_title='Precision',height=350)
        st.plotly_chart(fig,width='stretch')

        st.subheader('统计不确定性')
        prediction_path=ART/'predictions.csv'
        if not prediction_path.exists():
            st.info('尚无预测文件，无法估计置信区间。')
        else:
            predictions=load_predictions(str(prediction_path),prediction_path.stat().st_size,prediction_path.stat().st_mtime_ns)
            model_keys={'Logistic Regression':'lr','Linear SVM':'svm','DistilBERT':'distilbert'}
            present=[(name,model_keys[name]) for name in results
                     if model_keys.get(name) and f'{model_keys[name]}_pred' in predictions]
            intervals={name:bootstrap_f1(predictions.label,predictions[key+'_pred']) for name,key in present}
            st.dataframe(pd.DataFrame([{
                '模型':name,
                'Phishing F1':f"{value['f1']:.2%}",
                '95% 置信区间':f"[{value['lo']:.2%}, {value['hi']:.2%}]",
            } for name,value in intervals.items()]),hide_index=True,width='stretch')
            comparisons=[]
            for index,(name_a,key_a) in enumerate(present):
                for name_b,key_b in present[index+1:]:
                    test=mcnemar(predictions.label,predictions[key_a+'_pred'],predictions[key_b+'_pred'])
                    comparisons.append({
                        '对比':f'{name_a} vs {name_b}',
                        '仅前者正确':test['a_only_correct'],
                        '仅后者正确':test['b_only_correct'],
                        'McNemar p':f"{test['p_value']:.3f}",
                        '差异显著（p<0.05）':'是' if test['p_value']<0.05 else '否',
                    })
            if comparisons:
                st.dataframe(pd.DataFrame(comparisons),hide_index=True,width='stretch')
            st.caption('固定测试集上的百分位 bootstrap（2,000 次重采样）与精确 McNemar 检验；比较的是已保存的预测，不含阈值调优。未做多重比较校正，置信区间重叠与检验显著可以同时出现。')
            st.download_button('下载不确定性结果 JSON',json.dumps({'intervals':intervals},ensure_ascii=False,indent=2),
                               file_name='uncertainty.json',mime='application/json',key='uncertainty_download')

        st.subheader('校准与工作点')
        calibration=read_json('calibration.json')
        if not calibration or calibration.get('split_sha256')!=sha256_of(ART/'split.csv'):
            st.info('校准结果尚未生成或已过期。运行 python calibration.py 后显示。')
        else:
            st.dataframe(pd.DataFrame([{
                '模型':name,
                'Brier（校准后）':f"{entry['calibrated_test']['brier']:.4f}",
                'ECE（校准后）':f"{entry['calibrated_test']['ece']:.2%}",
                'Brier（原始）':f"{entry['raw_test']['brier']:.4f}" if entry['raw_test'].get('brier') is not None else '—（间隔值）',
            } for name,entry in calibration['models'].items()]),hide_index=True,width='stretch')
            points=[{
                '模型':name,
                '目标 FPR':f"{point['target_fpr']:.1%}",
                '阈值（验证集选）':f"{point['threshold']:.3f}",
                '测试集召回':f"{point['recall']:.2%}",
                '精确率':f"{point['precision']:.2%}",
                '实际 FPR':f"{point['fpr']:.2%}",
            } for name,entry in calibration['models'].items() for point in entry['operating_points']]
            st.dataframe(pd.DataFrame(points),hide_index=True,width='stretch')
            fig=go.Figure()
            for name,entry in calibration['models'].items():
                curve=entry['calibrated_test']['reliability']
                fig.add_trace(go.Scatter(x=[item['predicted'] for item in curve],y=[item['observed'] for item in curve],
                                         mode='lines+markers',name=name))
            fig.add_trace(go.Scatter(x=[0,1],y=[0,1],mode='lines',name='完全校准',line={'dash':'dash','color':'#94a3b8'}))
            fig.update_layout(title='校准曲线（测试集）',height=360,xaxis_title='预测概率',yaxis_title='实际正例比例')
            st.plotly_chart(fig,width='stretch')
            st.caption('Platt 校准与工作点阈值只在验证集上拟合和选择，测试集仅用于报告；目标 FPR 与实际 FPR 的差异来自两个子集的抽样波动。SVM 与 LR 的 decision_function 是间隔值而非概率，原始分数不可当作后验概率。')
            st.download_button('下载校准结果 JSON',json.dumps(calibration,ensure_ascii=False,indent=2),
                               file_name='calibration.json',mime='application/json',key='calibration_download')

        st.subheader('TF-IDF 特征对照')
        feature_analysis=read_json('feature_analysis.json')
        feature_model_files={'lr':ART/'lr.joblib','svm':ART/'svm.joblib'}
        current_feature_models={key:model_fingerprint(path,path.stat().st_size,path.stat().st_mtime_ns)
                                for key,path in feature_model_files.items() if path.exists()}
        feature_ready=(feature_analysis
                       and feature_analysis.get('split_sha256')==sha256_of(ART/'split.csv')
                       and feature_analysis.get('results_sha256')==sha256_of(ART/'results.json')
                       and feature_analysis.get('model_files')==current_feature_models)
        if feature_ready:
            st.caption(f"相同的 {feature_analysis['train_samples']:,} 封训练邮件和 {feature_analysis['validation_samples']:,} 封验证邮件；每个模型固定原先选出的 C，只改变 TF-IDF 的 n-gram 范围。以下均为验证集结果，不使用测试集选特征。")
            comparisons=pd.DataFrame([{
                '模型':name,
                '仅 unigram F1':f"{item['unigram']['validation_f1']:.2%}",
                'unigram + bigram F1':f"{item['unigram_bigram']['validation_f1']:.2%}",
                'F1 变化（百分点）':f"{item['delta_f1_percentage_points']:+.2f}",
                '仅 unigram 词项数':item['unigram']['feature_count'],
                '组合词项数':item['unigram_bigram']['feature_count'],
            } for name,item in feature_analysis['models'].items()])
            st.dataframe(comparisons,hide_index=True,width='stretch')
            st.caption('F1 变化为加入 bigram 后减去仅 unigram；正值表示验证集 F1 提升。')
            a,b=st.columns(2)
            with a: model_name=st.selectbox('查看模型词项',list(feature_analysis['models']),key='feature_model')
            with b: representation=st.selectbox('TF-IDF 设置',['unigram + bigram','仅 unigram'],key='feature_setting')
            setting='unigram_bigram' if representation=='unigram + bigram' else 'unigram'
            weights=feature_analysis['models'][model_name][setting]['top_terms']
            terms=pd.DataFrame([
                {'词项':term['term'],'权重':term['weight'],'方向':direction}
                for direction,values in [('偏向正常',weights['safe']),('偏向钓鱼',weights['phishing'])]
                for term in values
            ])
            fig=px.bar(terms,x='权重',y='词项',color='方向',orientation='h',
                       color_discrete_map={'偏向正常':'#128267','偏向钓鱼':'#c24136'},
                       title=f'{model_name} · 最高权重词项')
            fig.update_layout(height=540,yaxis={'categoryorder':'total ascending'})
            st.plotly_chart(fig,width='stretch')
            st.caption('正系数偏向钓鱼类，负系数偏向正常类；权重仅用于理解该线性模型的词项关联，不是因果解释或概率。')
            st.download_button('下载特征对照 JSON',json.dumps(feature_analysis,ensure_ascii=False,indent=2),
                               file_name='feature_analysis.json',mime='application/json')
        else:
            st.info('特征对照尚未生成或已过期。运行 python feature_analysis.py 后显示。')

        st.subheader('统一推理效率')
        benchmark=read_json('benchmark.json')
        model_files={'lr':ART/'lr.joblib','svm':ART/'svm.joblib','distilbert':ART/'distilbert/model.safetensors'}
        current_files={key:model_fingerprint(path,path.stat().st_size,path.stat().st_mtime_ns)
                       for key,path in model_files.items() if path.exists()}
        benchmark_ready=(benchmark
                         and benchmark.get('sample_count')==next(iter(results.values()))['test_samples']
                         and benchmark.get('split_sha256')==sha256_of(ART/'split.csv')
                         and benchmark.get('model_files')==current_files
                         and all(name in benchmark.get('models',{}) for name in results))
        if benchmark_ready:
            st.caption(f"同一台 {benchmark['device']} 设备 · 测试集 {benchmark['sample_count']:,} 封 · 每批 {benchmark['batch_size']} 封 · 预热后重复 {benchmark['repeats']} 次。完整推理包含 TF-IDF 或分词，不含模型加载。测于 {benchmark['measured_at'].replace('T',' ')[:16]}。")
            efficiency=pd.DataFrame([
                {'model':name,'f1':results[name]['f1'],**benchmark['models'][name]}
                for name in results
            ])
            display=pd.DataFrame({
                '模型':efficiency.model,
                'Phishing F1':efficiency.f1.map(lambda value:f'{value:.2%}'),
                '完整推理中位数 (ms/封)':efficiency.median_ms_per_email.map(lambda value:f'{value:.3f}'),
                '模型加载 (ms)':efficiency.load_ms.map(lambda value:f'{value:.0f}'),
            })
            st.dataframe(display,hide_index=True,width='stretch')
            fig=px.scatter(efficiency,x='median_ms_per_email',y='f1',text='model',color='model',
                           log_x=True,color_discrete_sequence=['#2364dc','#28a88b','#9a78d0'],
                           title='检测效果与完整推理耗时')
            for trace in fig.data:
                trace.update(marker_size=14,textposition={
                    'Logistic Regression':'bottom right',
                    'Linear SVM':'top right',
                    'DistilBERT':'top left',
                }[trace.name])
            fig.update_layout(showlegend=False,height=350)
            fig.update_xaxes(title='耗时 (ms/封，对数刻度)',range=[-1.5,1.6],
                             tickvals=[.1,1,10],ticktext=['0.1','1','10'])
            fig.update_yaxes(title='Phishing F1',tickformat='.1%',range=[efficiency.f1.min()-.01,efficiency.f1.max()+.01])
            st.plotly_chart(fig,width='stretch')
            st.caption('耗时为每轮全测试集总耗时除以邮件数后的中位数；加载时间单独测量一次。结果仅用于同一设备、同一设置下的比较。')
            with st.expander('评测环境与重复测量'): st.json(benchmark)
            st.download_button('下载效率评测 JSON',json.dumps(benchmark,ensure_ascii=False,indent=2),file_name='benchmark.json',mime='application/json')
        else:
            st.info('尚无与当前测试集匹配的统一评测结果。运行 python benchmark.py 后显示。')
        info=read_json('data_info.json')
        with st.expander('数据划分与复现信息'): st.json(info)
        ablation=read_json('length_ablation.json') or read_json('ablation.json')
        run_info=read_json('length_ablation_run.json')
        if ablation:
            st.subheader('输入长度消融（验证集）' if len(ablation)>1 else 'DistilBERT 训练配置与验证结果')
            table=pd.DataFrame(ablation)
            if 'validation_f1' in table: table['validation_f1']=table.validation_f1.map(lambda value:f'{value:.2%}')
            if 'validation_truncated_fraction' in table: table['validation_truncated_fraction']=table.validation_truncated_fraction.map(lambda value:f'{value:.1%}')
            if 'training_seconds' in table: table['training_seconds']=table.training_seconds.map(lambda value:f'{value/60:.1f} 分钟')
            st.dataframe(table,hide_index=True,width='stretch')
            st.caption('除最大输入长度外，数据划分、种子、学习率、批大小与训练轮数均保持不变；训练耗时为同一台机器上的结果。部署模型 artifacts/distilbert 不会被消融实验覆盖。')
            selected_metrics=(run_info or {}).get('test_metrics_selected') or {}
            if selected_metrics.get('max_length'):
                st.caption(f"选中配置（{selected_metrics['max_length']} token）在固定测试集上 Phishing F1 为 {selected_metrics['f1']:.2%}，Accuracy 为 {selected_metrics['accuracy']:.2%}，FPR 为 {selected_metrics['fpr']:.2%}；部署模型未更换。")
            seeds=read_json('length_ablation_seeds.json')
            if seeds:
                st.markdown('**多种子重复**')
                st.dataframe(pd.DataFrame([{
                    '最大输入长度':row['max_length'],
                    '种子数':len(row['seeds']),
                    '验证集 F1 均值':f"{row['f1_mean']:.2%}",
                    '标准差':f"{row['f1_sd']:.2%}" if row.get('f1_sd') else '—',
                    '取值范围':f"{row['f1_min']:.2%} – {row['f1_max']:.2%}",
                } for row in seeds]),hide_index=True,width='stretch')
                st.caption('相同数据划分与超参数下改变随机种子；标准差反映训练与初始化的波动，可用来判断两种输入长度之间的差异是否大于随机波动。')
            test_seeds=read_json('length_ablation_test.json')
            if test_seeds:
                st.markdown('**测试集 F1（每个配置都评估）**')
                st.dataframe(pd.DataFrame([{
                    '最大输入长度':row['max_length'],
                    '种子数':len(row['seeds']),
                    '测试集 F1 均值':f"{row['f1_mean']:.2%}",
                    '标准差':f"{row['f1_sd']:.2%}" if row.get('f1_sd') else '—',
                    '取值范围':f"{row['f1_min']:.2%} – {row['f1_max']:.2%}",
                } for row in test_seeds]),hide_index=True,width='stretch')
                st.caption('每个种子的两种输入长度都在固定测试集上评估，避免只评估验证集最优配置带来的选择偏差。')
            histories=[]
            for row in ablation:
                history=read_json(f'transformer-run/history-{row["max_length"]}.json')
                if history:
                    histories.extend(dict(entry,max_length=str(row['max_length'])) for entry in history)
            if histories:
                history=pd.DataFrame(histories)
                a,b=st.columns(2)
                if 'loss' in history:
                    with a: st.plotly_chart(px.line(history.dropna(subset=['loss']),x='epoch',y='loss',color='max_length',title='训练 Loss'),width='stretch')
                if 'eval_f1' in history:
                    with b: st.plotly_chart(px.line(history.dropna(subset=['eval_f1']),x='epoch',y='eval_f1',color='max_length',markers=True,title='验证集 Phishing F1'),width='stretch')
            with st.expander('DistilBERT 复现信息'): st.json(read_json('transformer_config.json'))
            if run_info:
                with st.expander('消融运行信息'): st.json(run_info)
        st.download_button('下载指标 JSON',json.dumps(results,ensure_ascii=False,indent=2),file_name='metrics.json',mime='application/json')
else:
    st.subheader('从错误中理解模型')
    p=ART/'predictions.csv'
    if not p.exists(): st.info('训练完成后可查看实际误分类样本。')
    else:
        df=pd.read_csv(p)
        analysis=read_json('error_analysis.json')
        source_paths={
            'predictions_sha256':p,
            'split_sha256':ART/'split.csv',
            'config_sha256':ART/'transformer_config.json',
            'tokenizer_sha256':ART/'distilbert/tokenizer.json',
        }
        current_sources={key:sha256_of(path)
                         for key,path in source_paths.items() if path.exists()}
        analysis_ready=(analysis and analysis.get('sources')==current_sources
                        and analysis.get('sample_count')==len(df))
        if analysis_ready:
            st.caption(f"固定测试集 {analysis['sample_count']:,} 封；统计对象是实际错判，不包含模型分数阈值调整。")
            only_one=sum(item['count'] for item in analysis['patterns'] if item['wrong_models']==1)
            all_three=next(item['count'] for item in analysis['patterns'] if item['wrong_models']==3)
            for col,(title,value) in zip(st.columns(3),[
                ('有模型错判',analysis['any_model_errors']),
                ('仅一个模型错判',only_one),
                ('三模型均错',all_three),
            ]): col.metric(title,value)

            overlaps=pd.DataFrame([item for item in analysis['patterns'] if item['count']])
            overlaps['模型数']=overlaps.wrong_models.astype(str)
            fig=px.bar(overlaps,x='count',y='display',orientation='h',color='模型数',text='count',
                       color_discrete_map={'1':'#2364dc','2':'#28a88b','3':'#9a78d0'},
                       title='互斥错误组合')
            fig.update_traces(textposition='outside',cliponaxis=False)
            fig.update_layout(showlegend=False,height=350,yaxis={'categoryorder':'total ascending'})
            fig.update_xaxes(title='邮件数',dtick=5)
            fig.update_yaxes(title=None)
            st.plotly_chart(fig,width='stretch')

            st.markdown('**错判邮件的文本特征**')
            feature_rows=pd.DataFrame([{
                '文本特征':item['feature'],
                '测试邮件':item['test_samples'],
                '任一模型错判':item['any_model_errors'],
                'LR 错判':item['errors_by_model']['lr'],
                'SVM 错判':item['errors_by_model']['svm'],
                'DistilBERT 错判':item['errors_by_model']['distilbert'],
            } for item in analysis['feature_summary']])
            st.dataframe(feature_rows,hide_index=True,width='stretch')
            st.caption('同一封邮件可命中多个特征，行数不能相加；这些规则只描述文本，不能证明模型出错的原因。')
            with st.expander('特征判定规则'): st.json(analysis['feature_rules'])
            st.download_button('下载错误分析 JSON',json.dumps(analysis,ensure_ascii=False,indent=2),
                               file_name='error_analysis.json',mime='application/json')

            st.subheader('检查具体邮件')
            model_name=st.selectbox('模型',['全部模型',*analysis['models'].values()],key='error_model')
            kind=st.radio('错误类型',['全部','误报：正常 → 钓鱼','漏报：钓鱼 → 正常'],horizontal=True,key='error_kind')
            pattern_options=['全部组合']+[item['display'] for item in analysis['patterns'] if item['count']]
            pattern_name=st.selectbox('错误组合',pattern_options,key='error_pattern')
            feature_name=st.selectbox('文本特征',['全部特征',*analysis['feature_rules']],key='error_feature')
            model_key=next((key for key,name in analysis['models'].items() if name==model_name),None)
            chosen_pattern=next((item['pattern'] for item in analysis['patterns']
                                 if item['display']==pattern_name),None)
            cases=[case for case in analysis['cases']
                   if (model_key is None or model_key in case['wrong_models'])
                   and (kind=='全部' or case['type']==kind[:2])
                   and (chosen_pattern is None or case['pattern']==chosen_pattern)
                   and (feature_name=='全部特征' or feature_name in case['features'])]
            cases.sort(key=lambda case:(-len(case['wrong_models']),case['id']))
            st.caption(f"匹配 {len(cases)} 条。邮件仅以纯文本显示，不渲染 HTML 或访问链接。")
            if cases:
                lookup=df.set_index('id')
                export=pd.DataFrame([{
                    'id':case['id'],'label':case['label'],'error_type':case['type'],
                    'wrong_models':case['pattern'],'features':'、'.join(case['features']),
                    'token_count':case['token_count'],'text':lookup.at[case['id'],'text'],
                } for case in cases])
                st.download_button('下载当前筛选 CSV',export.to_csv(index=False),
                                   file_name='filtered_errors.csv',mime='text/csv')
                show_all=st.checkbox('显示全部匹配样本',key='error_show_all')
                for case in cases if show_all else cases[:30]:
                    names='、'.join({'lr':'LR','svm':'SVM','distilbert':'DistilBERT'}[key]
                                   for key in case['wrong_models'])
                    with st.expander(f"样本 {case['id']} · {case['type']} · 错判：{names}"):
                        st.caption(f"文本特征：{'、'.join(case['features'])} · DistilBERT token 数：{case['token_count']}")
                        text=str(lookup.at[case['id'],'text'])
                        st.text(text[:10000])
                        if len(text)>10000: st.caption('仅展示前 10,000 字符；下载 CSV 可查看完整内容。')
            else: st.info('当前筛选没有匹配的错判邮件。')
        else:
            st.info('错误分析尚未生成或已过期。运行 python error_analysis.py 后显示分歧统计。')
            keys=[c[:-5] for c in df.columns if c.endswith('_pred')]
            key=st.selectbox('模型',keys,key='fallback_model')
            kind=st.radio('错误类型',['误报：正常 → 钓鱼','漏报：钓鱼 → 正常'],horizontal=True,key='fallback_kind')
            true=0 if kind.startswith('误报') else 1
            errors=df[(df.label==true)&(df[key+'_pred']!=df.label)]
            st.caption(f'共 {len(errors)} 条；邮件以纯文本显示，不渲染邮件 HTML。')
            for _,row in errors.head(30).iterrows():
                with st.expander(f"样本 {row['id']} · {len(str(row.text)):,} 字符"):
                    st.text(str(row.text)[:10000])
