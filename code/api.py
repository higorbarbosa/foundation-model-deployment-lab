import urllib.request,urllib.error,zipfile,statistics,math
from botocore.auth import SigV4Auth
from botocore.awsrequest import AWSRequest
ap=client('apigatewayv2')
lam=client('lambda')
if cmd=='api':
    with zipfile.ZipFile('function.zip','w',zipfile.ZIP_DEFLATED) as z:
        z.write('code/handler.py','handler.py')
    r=role('api','lambda',[allow('sagemaker:InvokeEndpoint',root),allow('bedrock:InvokeModel','arn:aws:bedrock:us-east-1::foundation-model/amazon.nova-micro-v1:0'),allow(['logs:CreateLogStream','logs:PutLogEvents','logs:CreateLogGroup'],f'arn:aws:logs:us-east-1:{acct}:log-group:/aws/lambda/{n}:*')])
    time.sleep(15)
    fun=lam.create_function(FunctionName=n,Runtime='python3.12',Role=r,Handler='handler.handler',Code=dict(ZipFile=P('function.zip').read_bytes()),MemorySize=512,Timeout=28,Environment=dict(Variables=dict(ENDPOINT=n)))['FunctionArn']
    a=ap.create_api(Name=n,ProtocolType='HTTP')
    aid=data['api']=a['ApiId']
    data['url']=a['ApiEndpoint']+'/route'
    save()
    integ=ap.create_integration(ApiId=aid,IntegrationType='AWS_PROXY',IntegrationUri=fun,PayloadFormatVersion='2.0')
    ap.create_route(ApiId=aid,RouteKey='POST /route',AuthorizationType='AWS_IAM',Target='integrations/'+integ['IntegrationId'])
    lam.add_permission(FunctionName=n,StatementId='route',Action='lambda:InvokeFunction',Principal='apigateway.amazonaws.com',SourceArn=f'arn:aws:execute-api:us-east-1:{acct}:{aid}/*/POST/route')
    ap.create_stage(ApiId=aid,StageName='$default',AutoDeploy=True)
    print('POST /route | AWS_IAM | Lambda 512 MB | Nova Micro + sklearn')
elif cmd=='clean':
    if 'api' in data:absent(ap.delete_api,ApiId=data['api'])
    absent(lam.delete_function,FunctionName=n)
else:
    creds=boto3.Session().get_credentials().get_frozen_credentials()
    def ask(ticket):
        raw=json.dumps(ticket).encode()
        req=AWSRequest(method='POST',url=data['url'],data=raw,headers={'Content-Type':'application/json'})
        SigV4Auth(creds,'execute-api','us-east-1').add_auth(req)
        start=time.perf_counter()
        try:
            with urllib.request.urlopen(urllib.request.Request(data['url'],raw,dict(req.headers)),timeout=35) as f:
                res=dict(status=f.status,**json.load(f))
        except urllib.error.HTTPError as e:res=dict(status=e.code,detail=e.read().decode()[:160])
        res.update(ms=round((time.perf_counter()-start)*1000),ticket=ticket)
        return res
    if cmd=='ask':
        print(ask(dict(kind=sys.argv[2],text=sys.argv[3])))
    elif cmd=='run':
        cases={'faq':['What is a pending charge?','What is a statement cycle?','What is a debit card?'],
               'priority':['A customer submitted a payroll slip but the proof of address is missing.',
               'The review team received both requested documents and is checking the signatures.',
               'A new application is on hold while the employer confirms employment.'],
               'transaction':['city taxi fare','fresh grocery market','electricity bill']}
        ep=status()
        if ep.get('EndpointStatus')!='InService':sys.exit('Wait for InService')
        report=dict(endpoint=n,instance=ep['ProductionVariants'][0]['CurrentInstanceCount'],
            image=sm.describe_model(ModelName=n+'-1')['PrimaryContainer']['Image'].split(':')[-1],
            region='us-east-1',until=data['until'],api=ap.get_routes(ApiId=data['api'])['Items'][0]['AuthorizationType'],
            memory=lam.get_function_configuration(FunctionName=n)['MemorySize'],runs=[])
        def make(k,i):
            return dict(kind=k,text=cases[k][i%3])
        report['invalid']=ask(dict(kind='unknown',text='test'))
        report['warm']=[ask(make(k,0)) for k in cases]
        print('Validation',report['invalid']['status'],'Warm-up',report['warm'],flush=True)
        if any(x['status']!=200 for x in report['warm']):sys.exit('Check deployment and model access')
        for name,workers,keys in [('Steady',1,['priority']*9),('Burst',3,['faq']*9),
                                  ('Local',3,['transaction']*9),('Mixed',3,list(cases)*4)]:
            tickets=[make(k,i//3 if name=='Mixed' else i) for i,k in enumerate(keys)]
            begun=time.time()
            with ThreadPoolExecutor(workers) as pool:
                rows=list(pool.map(ask,tickets))
            seconds=round(time.time()-begun,3)
            report['runs'].append(dict(name=name,workers=workers,seconds=seconds,rows=rows))
            print(name,seconds,[r['status'] for r in rows],flush=True)
        P('run.json').write_text(json.dumps(report))
    elif cmd=='metrics':
        import datetime as dt
        report=json.loads(P('run.json').read_text())
        cw=client('cloudwatch')
        now=dt.datetime.now(dt.timezone.utc)
        metrics={}
        for ns,key,dims,stat in [('AWS/Lambda','Invocations',{'FunctionName':n},'Sum'),
           ('AWS/Lambda','Duration',{'FunctionName':n},'Average'),
           ('AWS/SageMaker','Invocations',{'EndpointName':n,'VariantName':'AllTraffic'},'Sum'),
           ('AWS/SageMaker','ModelLatency',{'EndpointName':n,'VariantName':'AllTraffic'},'Average')]:
            pts=cw.get_metric_statistics(Namespace=ns,MetricName=key,Dimensions=[dict(Name=k,Value=v) for k,v in dims.items()],StartTime=now-dt.timedelta(hours=1),EndTime=now,Period=60,Statistics=[stat])['Datapoints']
            metrics[ns+'/'+key]=sorted([(p['Timestamp'].isoformat(),round(p[stat],2)) for p in pts])
        print(metrics)
        report['metrics']=metrics
        P('run.json').write_text(json.dumps(report))
