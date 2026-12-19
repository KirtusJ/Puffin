/* RoBird for the x86-64 PCP-OS research guest. No host inference. */
typedef unsigned char B;
typedef unsigned U;
typedef unsigned long W;
typedef long I;
_Static_assert(sizeof(W)==8 && sizeof(U)==4,"x86-64 required");
#include "model.h"
void *memset(void *d,int c,W n){
    void *p=d;
    __asm__ volatile("rep stosb":"+D"(p),"+c"(n):"a"(c):"memory");
    return d;
}
void *memcpy(void *d,const void *s,W n){
    void *p=d;
    __asm__ volatile("rep movsb":"+D"(p),"+S"(s),"+c"(n)::"memory");
    return d;
}
static I os(I n,I a,I b,I c,I d,I e,I f){
    register I d4 __asm__("r10")=d,d5 __asm__("r8")=e,d6 __asm__("r9")=f;
    I r;
    __asm__ volatile("syscall":"=a"(r):"a"(n),"D"(a),"S"(b),"d"(c),
                     "r"(d4),"r"(d5),"r"(d6):"rcx","r11","memory");
    return r;
}
static int length(const char *s){int n=0;while(s[n])n++;return n;}
static void send(const char *s){
    I n=length(s);
    while(n){
        I z=os(1,1,(I)s,n,0,0,0);
        if(z<=0)return;
        n-=z;s+=z;
    }
}
static void note(const char *s){send(s);send("\n");}
static void exitapp(int status){
    os(60,status,0,0,0,0,0);
    __builtin_unreachable();
}
static void need(int ok){if(!ok){note("RB fault");exitapp(7);}}
static void append(char *d,int cap,const char *s){
    int a=length(d),n=length(s);
    need(a+n<cap);
    memcpy(d+a,s,n+1);
}
#define ADD(d,s) append((d),sizeof(d),(s))
static const char *decimal(W v){
    static char b[22];
    int n=21;
    do{b[--n]='0'+v%10;v/=10;}while(v);
    return b+n;
}
static W get(const B *p,int n){
    W r=0;
    while(n)r=(r<<8)+p[--n];
    return r;
}
static void put(B *p,W v,int n){while(n--){*p++=(B)v;v>>=8;}}
extern void emp_sysv(void *);
static B box[16384] __attribute__((aligned(64)));
static B *const reply=box+32;
static W value,calls,steps;
static int exec(const B *code,U n,const B *arg,U len,U expected){
    need(n<=8208 && len<=256);
    put(box+496,n,4);put(box+500,len,4);put(box+504,1048576,4);
    memcpy(box+512,arg,len);
    memcpy(box+1024,code,n);
    emp_sysv(box);
    calls++;
    steps+=get(box+8,4);
    U status=get(box,4);
    if(status){
        need(!get(box+12,4) && !get(box+16,8));
        return status;
    }
    need(get(box+12,4)==expected);
    value=get(box+16,8);
    return 0;
}
#define RUN(id,b,n) exec(img_##id,sizeof(img_##id),(b),sizeof(b),(n))
typedef struct {U t,seed;char name[13];} Request;
static Request current={0,17,"Mira"};
static char story[648],draft[648];
static B editor[40];
static U cursor;
static int terminal,help,replace;
static const char *error;
static W lastcalls,laststeps;

static U parse(const B *line,Request *r){
    int status=exec(img_parse,sizeof(img_parse),line,40,24);
    if(status){
        need(status>=32 && status<=37);
        return 255;
    }
    need(value<=21 && reply[12]>=1 && reply[12]<=12);
    r->t=value;
    r->seed=get(reply+16,8);
    need(r->seed>=1 && r->seed<=9999);
    memcpy(r->name,reply,reply[12]);
    r->name[reply[12]]=0;
    return r->t;
}
static U choose(B *packet){
    need(!exec(img_pick,sizeof(img_pick),packet,148,9));
    need(value<4 && reply[8]==packet[8+value]);
    memcpy(packet,reply,8);
    return value;
}
static void generate(const Request *r,int equal){
    U topic=r->t,last=32;
    B choices[148]={0},h[16]={0},tile[160],args[152]={0};
    W start=calls,initial=steps;
    need(topic<16);
    put(choices,r->seed,8);
    for(int i=0;i<4;i++)choices[8+i]=i;
    memcpy(choices+16,mod+topic*16,16);
    const char *word=noun[topic*4+choose(choices)];
    args[1]=length(r->name);args[2]=length(word);
    need(args[1]<=12 && args[2]<=32);
    memcpy(args+8,r->name,args[1]);
    memcpy(args+24,word,args[2]);
    draft[0]=0;
    for(U phase=0;phase<4;phase++){
        memcpy(tile,h,16); /* Both halves must read the same old state. */
        for(U i=0;i<16;i+=8){
            memcpy(tile+16,emb+last*16+i,8);
            memcpy(tile+24,cue+topic*16+i,8);
            memcpy(tile+32,recur+i*16,128);
            need(!RUN(state,tile,8));
            memcpy(h+i,reply,8);
        }
        memcpy(tile,h,16);
        for(U i=0;i<32;i+=8){
            memcpy(tile+16,bias+i*2,16);
            memcpy(tile+32,readout+i*16,128);
            need(!RUN(weight,tile,64));
            for(U j=0;j<8;j++){
                W w=get(reply+8*j,8);
                need(w && w<(1<<24));
                put(choices+16+4*(i+j),equal?1:w,4);
            }
        }
        U row=topic*16+phase*4;
        memcpy(choices+8,label+row,4);
        U which=row+choose(choices);
        last=label[which];
        need(last<32);
        args[0]=length(clause[which]);
        need(args[0]<=96);
        memcpy(args+56,clause[which],args[0]);
        need(!RUN(write,args,160));
        need(value>0 && value<160 && reply[value]==0 && reply[value-1]=='.');
        if(phase)ADD(draft," ");
        ADD(draft,(char*)reply);
    }
    lastcalls=calls-start;laststeps=steps-initial;
    need(lastcalls==33);
}
static void accept(Request r){
    generate(&r,0);
    current=r;cursor=r.t;
    memcpy(story,draft,length(draft)+1);
    send("RB text ");note(story);
}
static void test_panel(void){
    W base=calls;
    for(U i=0;i<sizeof(uniform);i++){
        B b[40]={0};
        int n=length(tests[i]);
        need(n<=32);
        b[2]=b[3]=n;
        memcpy(b+8,tests[i],n);
        Request r={0};
        need(parse(b,&r)<16);
        generate(&r,uniform[i]);
        send("RB case ");note(draft);
    }
    send("RB panel ");note(decimal(calls-base));
}
static void preset(void){
    char cmd[33]={0};
    ADD(cmd,topics[cursor]);ADD(cmd," ");ADD(cmd,current.name);
    ADD(cmd," ");ADD(cmd,decimal(current.seed));
    memset(editor,0,40);
    editor[2]=editor[3]=length(cmd);
    memcpy(editor+8,cmd,editor[2]);
    replace=1;
}
static void act(U event,B ch){
    if(replace && event==1)memset(editor,0,40);
    editor[0]=event;editor[1]=ch;
    need(!RUN(line,editor,40));
    memcpy(editor,reply,40);
    need(editor[2]<=32 && editor[3]<=editor[2] && value<=16);
    if(event!=12 && event!=15)replace=0;
    error=0;
    U action=value;
    if(action==16){error="Line full. Use up to 32 characters.";return;}
    if(action==11){note("RB exit");exitapp(0);}
    if(action==15){help=!help;return;}
    if(action==12){terminal=!terminal;help=0;return;}
    if(action==13 || action==14){
        cursor=(cursor+(action==14?1:15))%16;
        preset();help=0;return;
    }
    if(action==10){
        Request r=current;
        r.seed=r.seed%9999+1;
        accept(r);preset();help=0;return;
    }
    if(action==9){
        Request r={0};
        U id=parse(editor,&r);
        if(id==255){
            error="Use a listed topic, a name of 1-12 letters and a seed of 1-9999.";
            note("RB rejected");
            return;
        }
        replace=1;help=0;
        if(id<16){accept(r);preset();}
        else if(id==16)help=1;
        else if(id==17)act(10,0);
        else if(id==18){memset(editor,0,40);story[0]=0;}
        else if(id==19)act(11,0);
        else terminal=(id==21);
        return;
    }
    if(event==1 || event==6 || event==7)help=0;
}
#include "view.h"

static void key(int code,int shift){
    static const char map[128]={[2]='1','2','3','4','5','6','7','8','9','0',
        [16]='q','w','e','r','t','y','u','i','o','p',[30]='a','s','d','f','g','h','j','k','l',
        [44]='z','x','c','v','b','n','m',[57]=' '};
    static const B action[128]={[1]=11,[14]=6,[15]=10,[28]=9,[59]=15,[60]=12,[71]=4,
        [72]=13,[75]=2,[77]=3,[79]=5,[80]=14,[83]=7,[61]=8};
    if(code==68){test_panel();return;}
    if(action[code]){act(action[code],0);return;}
    B c=map[code];
    if(shift && c>='a' && c<='z')c-=32;
    if(c)act(1,c);
}
__asm__(".global _start\n_start:\n cld\n andq $-16,%rsp\n call start\n ud2\n");
void start(void){
    U d[6]={1920,1080};
    I fd=os(2,(I)"/dev/fb0",2,0,0,0,0),kb=os(2,(I)"/dev/kbd",0x800,0,0,0,0);
    need(fd>=0 && kb>=0 && !os(16,fd,0x5002,(I)d,0,0,0));
    need(d[0]==1920 && d[1]==1080 && d[2]==7680 && d[3]==2 && d[4]<=1);
    I ptr=os(9,0,8L*1920*1080,3,1,fd,0);
    need(ptr>0);
    int back=1-d[4],dirty=1,shift=0;
    preset();act(9,0);
    for(;;){
        if(dirty){
            draw((U*)ptr+back*1920*1080);
            need(!os(16,fd,0x5003,back,0,0,0));
            back=1-back;dirty=0;
            note(terminal?"RB cli":"RB gui");
        }
        B pair[2];
        while(os(0,kb,(I)pair,2,0,0,0)==2){
            int k=pair[0]&127,down=!(pair[1]&1);
            if(k==42 || k==54){shift=down;continue;}
            if(down){key(k,shift);dirty=1;}
        }
        if(!dirty){I pause[2]={0,8000000};os(35,(I)pause,0,0,0,0,0);}
    }
}
