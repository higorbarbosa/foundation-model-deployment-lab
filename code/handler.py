"""Explicit routing. Never calls or purchases provisioned capacity."""
import boto3, json, os, time
from botocore.config import Config
cfg=Config(retries={'total_max_attempts':1},connect_timeout=3,read_timeout=20)
br=boto3.client('bedrock-runtime',config=cfg)
sm=boto3.client('sagemaker-runtime',config=cfg)
model='amazon.nova-micro-v1:0'

def handler(event,context):
    def reply(status,**kw):
        return {'statusCode':status,'headers':{'content-type':'application/json'},'body':json.dumps(kw)}
    try:
        data=json.loads(event.get('body') or '{}')
        kind,text=data['kind'],data['text'].strip()
        if kind not in ('faq','priority','transaction') or not 1<=len(text)<=400:
            raise ValueError
    except (ValueError,KeyError,AttributeError,TypeError):
        return reply(400,error='Expected faq, priority or transaction and 1-400 characters')
    started=time.perf_counter()
    try:
        if kind=='transaction':
            r=sm.invoke_endpoint(EndpointName=os.environ['ENDPOINT'],ContentType='application/json',Accept='application/json',Body=json.dumps({'text':text}))
            result=dict(route='SageMaker CPU',answer=json.loads(r['Body'].read())['category'])
        else:
            instruction=('Summarize the case for an agent. Do not make a credit decision.' if kind=='priority'
                         else 'Explain the banking term in plain English. No financial advice.')
            r=br.converse(modelId=model,system=[{'text':instruction+' One short sentence only.'}],
                messages=[{'role':'user','content':[{'text':text}]}],inferenceConfig={'temperature':0,'maxTokens':64})
            result=dict(route='Bedrock On-Demand',answer=r['output']['message']['content'][0]['text'],
                tokensIn=r['usage']['inputTokens'],tokensOut=r['usage']['outputTokens'],stop=r['stopReason'])
        return reply(200,serviceMs=round((time.perf_counter()-started)*1000),**result)
    except Exception as e:
        code=getattr(e,'response',{}).get('Error',{}).get('Code',type(e).__name__)
        print('Inference failed',code)
        return reply(502,error=code)
