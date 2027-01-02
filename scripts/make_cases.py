"""조판 요소 시험 문서를 크롬으로 만든다. 요소마다 꾸밈이 있는 판과 꾸밈만 지운 판을 함께 만들어, 두 판의 차이를 꾸밈의 정답으로 쓴다.

python scripts/make_cases.py corpus/cases   (playwright와 Chrome이 필요하다)"""
import sys,json,re
from pathlib import Path
from playwright.sync_api import sync_playwright
T={'tw':'張擇端畫了清明上河圖，孟元老寫了東京夢華錄。這兩部作品都記下了北宋都城汴京的樣子；後來的人讀了，很受感動！老師問：「你們讀過嗎？」學生答道：「讀過，也很喜歡。」大家談了很久，才慢慢散去。',
   'cn':'张择端画了清明上河图，孟元老写了东京梦华录。这两部作品都记下了北宋都城汴京的样子；后来的人读了，很受感动！老师问：“你们读过吗？”学生答道：“读过，也很喜欢。”大家谈了很久，才慢慢散去。',
   'ja':'張択端は清明上河図を描き、孟元老は東京夢華録を著した。この二つの作品は、いずれも北宋の都であった汴京のようすを伝えている。先生は「読んだことがありますか」と尋ね、学生は「はい、とても好きです」と答えた。みなは長いあいだ語り合った。',
   'ko':'장택단은 청명상하도를 그렸고, 맹원로는 동경몽화록을 지었다. 두 작품은 모두 북송의 서울이던 변경의 모습을 전한다. 선생이 “읽어 본 적이 있습니까?” 하고 묻자, 학생은 “네, 아주 좋아합니다.” 하고 대답했다. 모두 오랫동안 이야기를 나누었다.'}
W={'tw':['張擇端','孟元老','清明上河圖','東京夢華錄','北宋','很受感動'],'cn':['张择端','孟元老','清明上河图','东京梦华录','北宋','很受感动'],
   'ja':['張択端','孟元老','清明上河図','東京夢華録','北宋','長いあいだ'],'ko':['장택단','맹원로','청명상하도','동경몽화록','북송','오랫동안']}
RUBY={'tw':['ㄓㄤㄗㄜˊㄉㄨㄢ','ㄇㄥˋㄩㄢˊㄌㄠˇ','','','ㄅㄟˇㄙㄨㄥˋ',''],'cn':['zhāngzéduān','mèngyuánlǎo','','','běisòng',''],'ja':['ちょうたくたん','もうげんろう','せいめいじょうがず','とうけいむかろく','ほくそう',''],'ko':['張擇端','孟元老','淸明上河圖','東京夢華錄','北宋','']}
BP=dict(zip('張擇端畫了清明上河圖孟元老寫東京夢華錄這兩部作品都記下北宋城汴的樣子後來人讀很受感動','ㄓㄤ ㄗㄜˊ ㄉㄨㄢ ㄏㄨㄚˋ ㄌㄜ˙ ㄑㄧㄥ ㄇㄧㄥˊ ㄕㄤˋ ㄏㄜˊ ㄊㄨˊ ㄇㄥˋ ㄩㄢˊ ㄌㄠˇ ㄒㄧㄝˇ ㄉㄨㄥ ㄐㄧㄥ ㄇㄥˋ ㄏㄨㄚˊ ㄌㄨˋ ㄓㄜˋ ㄌㄧㄤˇ ㄅㄨˋ ㄗㄨㄛˋ ㄆㄧㄣˇ ㄉㄡ ㄐㄧˋ ㄒㄧㄚˋ ㄅㄟˇ ㄙㄨㄥˋ ㄔㄥˊ ㄅㄧㄢˋ ㄉㄜ˙ ㄧㄤˋ ㄗ˙ ㄏㄡˋ ㄌㄞˊ ㄖㄣˊ ㄉㄨˊ ㄏㄣˇ ㄕㄡˋ ㄍㄢˇ ㄉㄨㄥˋ'.split()))
FONT={'tw':['Songti TC','PingFang TC'],'cn':['Songti SC','PingFang SC'],'ja':['YuMincho','Hiragino Kaku Gothic ProN'],'ko':['AppleMyungjo','Apple SD Gothic Neo']}
LG={'tw':'zh-TW','cn':'zh-CN','ja':'ja','ko':'ko'}
def zig(v,side):
    a="<svg xmlns='http://www.w3.org/2000/svg' width='%d' height='%d'><path d='%s' fill='none' stroke='black' stroke-width='.8'/></svg>"
    s=a%((4,8,'M.5 0 L3.5 4 L.5 8') if v else (8,4,'M0 3.5 L4 .5 L8 3.5')); p={(0,'a'):'top',(0,'b'):'bottom',(1,'a'):'right',(1,'b'):'left'}[v,side]
    return 'background:url("data:image/svg+xml,%s") %s repeat-%s;padding-%s:3.5px;-webkit-box-decoration-break:clone;'%(s.replace('<','%3C').replace('>','%3E').replace('#','%23'),p,'y' if v else 'x',p)
def cases(v):
    """side a: 세로쓰기의 오른쪽·가로쓰기의 위, b: 왼쪽·아래"""
    line=lambda st,sd:f'text-decoration:{"underline" if v or sd=="b" else "overline"} {st} 1px;text-underline-offset:.16em;text-underline-position:{"left" if sd=="b" else "right"};' if v else f'text-decoration:{"underline" if sd=="b" else "overline"} {st} 1px;text-underline-offset:.16em;'
    C={'plain':''}
    for st in('solid','double','dotted','dashed','wavy'):
        for sd in'ab':C[f'line_{st}_{sd}']=line(st,sd)
    for sd in'ab':C[f'zigzag_{sd}']=zig(v,sd)
    for n,m in(('sesame','filled sesame'),('dot','filled dot'),('circle','open circle'),('bull','open double-circle'),('tri','filled triangle')):
        for sd in'ab':
            if n in('sesame','dot','circle') or sd=='a':C[f'em_{n}_{sd}']=f'text-emphasis:{m};text-emphasis-position:{"over right" if sd=="a" else ("over left" if v else "under right")};'
    C['box']='border:1px solid #000;padding:1px;'; C['shade']='background:#ddd;'; C['strike']='text-decoration:line-through 1px;'
    return C
def spans(l,css):
    t=T[l]
    for w in W[l]: t=t.replace(w,f'<span class="d">{w}</span>')
    return t
def body(l,n,v):
    t=T[l]
    if n.startswith('ruby'):
        for w,r in zip(W[l],RUBY[l]):
            if r:t=t.replace(w,f'<ruby>{w}<rt>{r}</rt></ruby>')
    elif n=='bopomofo': t=''.join((f'<span class="z">{c}<span class="y">{BP[c]}</span></span>' if c in BP else f'<span class="z">{c}</span>') for c in t) if not v else ''.join(f'<ruby>{c}<rt>{BP[c]}</rt></ruby>' if c in BP else c for c in t)
    elif n=='warichu':
        w=W[l][1]; x={'tw':'宋代文人號幽蘭居士','cn':'宋代文人号幽兰居士','ja':'宋代の文人で幽蘭居士と号す','ko':'송나라 문인 호는 유란거사'}[l]; t=t.replace(w,f'{w}（<span class="w">{x}</span>）')
    elif n=='tcy': t=t.replace(W[l][4],W[l][4]+'<span class="t">12</span>'+{'ko':'세기','ja':'世紀'}.get(l,'世紀' if l=='tw' else '世纪'))
    elif n=='latin': t=t.replace(W[l][4],W[l][4]+(' Northern Song ' if l=='ko' else 'Northern Song')).replace(W[l][2],W[l][2]+'（1085–1145）')
    elif n=='notes': t=t.replace(W[l][2],W[l][2]+'<sup class="d">1)</sup>').replace(W[l][3],W[l][3]+'<sup class="d">[2]</sup>').replace(W[l][4],W[l][4]+'<sup class="d">＊</sup>')
    elif n=='dashes': t=t.replace(W[l][3],W[l][3]+'——'+W[l][2]+'——').replace(W[l][5],W[l][5]+'……')
    elif n=='brackets': t=t.replace(W[l][2],'《'+W[l][2]+'》').replace(W[l][3],'〈'+W[l][3]+'〉').replace(W[l][0],'【'+W[l][0]+'】').replace(W[l][4],'〔'+W[l][4]+'〕').replace(W[l][1],W[l][1]+'・'+W[l][0]).replace(W[l][5],W[l][5]+'！？')
    elif n=='bangjeom': t=re.sub('([가-힣])',lambda m:('<i class="d">·</i>' if ord(m[1])%3==0 else '<i class="d">:</i>' if ord(m[1])%7==0 else '')+m[1],t)
    elif n!='plain': t=spans(l,None)
    return t
EXTRA={'ruby_a':'rt{font-size:.5em}','ruby_b':'ruby{ruby-position:under}rt{font-size:.5em}','bopomofo':'.z{display:inline-block;text-indent:0;white-space:nowrap;position:relative;padding-right:.5em}.y{position:absolute;right:.08em;top:0;bottom:0;writing-mode:vertical-rl;font-size:.3em;line-height:1;text-align:center;letter-spacing:0;text-indent:0}rt{font-size:.3em}',
 'warichu':'.w{display:inline-block;font-size:.5em;line-height:1.05;vertical-align:middle;text-indent:0;text-align:start;VW}','tcy':'.t{text-combine-upright:all}','latin':'','notes':'sup{font-size:.55em;line-height:0}','dashes':'','brackets':'','bangjeom':'i{font-style:normal;font-size:.7em;letter-spacing:-.1em}'}
def main(out):
    out=Path(out); (out/'on').mkdir(parents=True,exist_ok=True); (out/'off').mkdir(exist_ok=True); J={}
    with sync_playwright() as p:
        b=p.chromium.launch(channel='chrome'); g=b.new_page()
        for l in T:
            for v in(0,1):
                L=[(n,'.d{%s}'%c) for n,c in cases(v).items()]+list(EXTRA.items())
                for i,(n,c) in enumerate(L):
                    if (n=='tcy' and not v) or (n=='bopomofo' and l!='tw') or (n=='bangjeom' and l!='ko'): continue
                    f=FONT[l][(i+v)%2]; k=f'{l}_{"v" if v else "h"}_{n}'; x=body(l,n,v); c=c.replace('VW',('height' if v else 'width')+':%.1fem'%(6.6 if l in('ja','ko') else 5.1))
                    lh=1.9 if not n.startswith('ruby') and n not in('bopomofo',) else 2.1
                    for m in('on','off'):
                        hide='' if m=='on' else '.d{text-decoration-color:transparent!important;text-emphasis-color:transparent!important;border-color:transparent!important;background:none!important}rt,.y,sup,i,.w{color:transparent!important}'
                        g.set_content(f'<html lang="{LG[l]}"><style>@page{{size:128mm 182mm;margin:16mm}}body{{margin:0;font:10.5pt/{lh} "{f}";text-align:justify;{"writing-mode:vertical-rl;height:150mm;" if v else ""}}}p{{margin:0;text-indent:{1 if l in("ja","ko") else 2}em}}{c}{hide}</style><p>{x+x}</p><p>{x}</p>')
                        g.pdf(path=str(out/m/f'{k}.pdf'),prefer_css_page_size=True,print_background=True,page_ranges='1')
                    J[k]=dict(lang=l,vertical=bool(v),kind=n,font=f,text=re.sub('<(rt|sup|i|span class="[yw]")[^>]*>.*?</(rt|sup|i|span)>','',x+x+x) if False else '',seg=re.sub('<[^>]+>','',T[l]))
        b.close()
    (out/'cases.json').write_text(json.dumps(J,ensure_ascii=False,indent=0)); print(len(J))
if __name__=='__main__': main(sys.argv[1])
