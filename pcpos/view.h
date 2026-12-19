/* Immediate mode console and reading view. All coordinates are device pixels. */
#define WIDTH 1920
#define HEIGHT 1080
#define PAPER 0xfaf8f1
#define INK 0x153633
#define PINE 0x113732
#define HINT 0x48645d
#define GOLD 0xf3c975
#define MINT 0xafd9c7
static U *pixels;
static int min(int a,int b){return a<b?a:b;}
static int max(int a,int b){return a>b?a:b;}
static void rect(int x,int y,int w,int h,U rgb){
    need(x>=0 && y>=0 && w>=0 && h>=0 && x+w<=WIDTH && y+h<=HEIGHT);
    for(int j=y;j<y+h;j++){
        U *p=pixels+j*WIDTH+x;
        for(int i=0;i<w;i++)p[i]=rgb;
    }
}
static U mix(U a,U b,U t){
    U p=((a&0xff00ff)*(256-t)+(b&0xff00ff)*t)&0xff00ff00;
    U q=((a&0x00ff00)*(256-t)+(b&0x00ff00)*t)&0x00ff0000;
    return (p|q)>>8;
}
static const B *glyph(U face,B c){
    need(face<6 && c>=32 && c<=126);
    return atlas+(95*face+c-32)*12;
}
static int drawtext(int x,int y,const char *s,int face,U color,int paint){
    for(;*s;s++){
        const B *g=glyph(face,*s);
        if(paint){
            int l=x+(signed char)g[4],top=y+(signed char)g[5],w=g[6],h=g[7];
            need(l>=0 && l+w<=WIDTH && top>=0 && top+h<=HEIGHT);
            const B *p=atlas+6840+get(g,4);
            int col=0,row=0;
            for(int count=0;count<w*h;p+=2){
                for(int n=p[0];n>0;n--){
                    U *dst=pixels+(top+row)*WIDTH+l+col;
                    if(p[1])*dst=p[1]==255?color:mix(*dst,color,p[1]);
                    if(++col==w){row++;col=0;}
                }
                count+=p[0];
            }
        }
        x+=g[8];
    }
    return x;
}
static int text(int x,int y,const char *s,int face,U c){return drawtext(x,y,s,face,c,1);}
static int width(const char *s,int f){return drawtext(0,0,s,f,0,0);}
static int wrap(int x,int y,int right,const char *s,int f,int gap,U c,int limit){
    int col=x;
    while(*s){
        char word[128];int n=0;
        while(*s && *s!=' '){need(n<127);word[n++]=*s++;}
        word[n]=0;if(*s)s++;
        int w=width(word,f);
        if(col+w>right){y+=gap;col=x;}
        need(y<=limit && col+w<=right);
        col=text(col,y,word,f,c)+width(" ",f);
    }
    return y;
}
static void tri(int a,int b,int c,int d,int e,int f,U shade){
    int start=min(b,min(d,f)),end=max(b,max(d,f));
    int x[4]={a,c,e,a},y[4]={b,d,f,b};
    for(int j=start;j<end;j++){
        int l=WIDTH,r=0;
        for(int i=0;i<3;i++){
            int u=y[i],v=y[i+1];
            if((u<=j && j<v)||(v<=j && j<u)){
                int t=x[i]+(j-u)*(x[i+1]-x[i])/(v-u);
                l=min(l,t);r=max(r,t);
            }
        }
        if(r>l)rect(l,j,r-l,1,shade);
    }
}
static void sun(int x,int y,int r,U c){
    for(int j=-r;j<=r;j++){
        int a=0;
        while((a+1)*(a+1)+j*j<=r*r)a++;
        rect(x-a,y+j,2*a+1,1,c);
    }
}
static void bird(int x,int y,int d,U light,U mid,U dark){
#define P(a,b) x+((a)*d)/100,y+((b)*d)/100
    tri(P(40,50),P(8,16),P(62,38),mid);
    tri(P(0,70),P(42,41),P(71,47),dark);
    tri(P(15,52),P(49,46),P(78,56),mid);
    tri(P(40,57),P(59,32),P(100,29),light);
    tri(P(68,48),P(75,31),P(100,29),GOLD);
    tri(P(45,50),P(32,0),P(68,49),light);
    tri(P(45,50),P(32,0),P(52,35),mid);
#undef P
}
static void pine(int x,int y,int h,U c){
    int w=h/5;
    for(int i=0;i<3;i++){
        int t=y-h+i*h/5;
        tri(x,t,x-w*(i+2)/4,t+h*3/5,x+w*(i+2)/4,t+h*3/5,c);
    }
}
static void scene(void){
    for(int y=0;y<290;y++)
        rect(504,52+y,1336,1,mix(0x8dc6be,0xffe3ac,min(y*256/195,256)));
    sun(1478,172,78,0xffedb7);
    // Piecewise-linear far ridge. The lower shore reflects the evening light.
    const int ridge[][2]={{504,165},{656,113},{810,201},{954,125},{1060,185},
        {1168,157},{1380,234},{1562,172},{1617,191},{1760,117},{1840,164}};
    for(int i=0;i<10;i++){
        int a=ridge[i][0],b=ridge[i][1],c=ridge[i+1][0],d=ridge[i+1][1];
        for(int x=a;x<c;x++){
            int t=b+(d-b)*(x-a)/(c-a);
            rect(x,t,1,250-t,d>b?0x84aca2:0xa6bfb0);
        }
    }
    for(int y=250;y<342;y++){
        rect(504,y,1336,1,mix(0xc1d7be,0x579999,(y-250)*2));
        if(y%4==0){
            int w=15+(y*183)%47;
            rect(1478-w+(y*71)%21-10,y,2*w,2,0xf9dc9c);
        }
    }
    tri(504,156,504,260,1320,260,0x518b83);
    tri(1840,164,1840,255,1510,255,0x52887c);
    tri(504,215,504,284,1130,284,0x2a6861);
    tri(1840,215,1840,287,1570,287,0x22655f);
    tri(504,235,504,342,1080,342,0x12433e);
    tri(1840,253,1840,342,1600,342,0x144e47);
    for(int i=0;i<22;i++)pine(536+16*i,268+i/2,26+(i*259)%89,0x2a6861);
    for(int i=0;i<13;i++)pine(1816-11*i,315+i,22+(i*73)%80,0x144e47);
    for(int i=0;i<14;i++)pine(542+18*i,304+i*2,45+(i*97)%121,0x12433e);
    bird(1148,102,110,0xfff9e5,0x3b7971,0x133935);
    bird(1284,105,44,0x316761,0x234942,0x163c38);
    bird(1109,155,39,0x316761,0x234942,0x163c38);
}
static int hot(int x,int y,const char *key,const char *desc,U keyc,U descc){
    x=text(x,y,key,1,keyc);
    return text(x+12,y,desc,1,descc)+38;
}
static void field(int x,int y,int f,U ink,U caret){
    char line[33]={0};
    memcpy(line,editor+8,editor[2]);
    text(x,y,line,f,ink);
    line[editor[3]]=0;
    rect(x+width(line,f)+1,y-30,3,38,caret);
}
static void usage(int x,int y,U fg,U dim){
    text(x,y,"Topic   Name   Seed",4,fg);
    text(x,y+57,"Try  kite Mira 17  or enter a topic alone. The name and seed are optional.",2,fg);
    text(x,y+101,"Names use 1 to 12 letters. A seed from 1 to 9999 repeats the same story.",2,fg);
    text(x,y+166,"Up / Down     Browse topics                Tab     Next seed                 F3     Clear line",1,dim);
    text(x,y+210,"Left / Right    Move cursor                  Home / End     Jump            Del     Delete",1,dim);
    text(x,y+272,"Commands     help      next      clear      gui      cli      quit",1,dim);
}
static void book(void){
    rect(0,0,WIDTH,HEIGHT,PAPER);rect(0,0,424,HEIGHT,PINE);
    bird(43,47,85,PAPER,0x81c7b4,GOLD);
    text(144,98,"RoBird",5,PAPER);
    text(50,146,"STORY WORKSHOP",0,MINT);
    rect(50,194,324,1,0x41625b);
    text(50,252,"Choose a topic",1,PAPER);
    for(U i=0;i<16;i++){
        int x=39+(i/8)*174,y=320+(i%8)*71;
        if(i==cursor)rect(x,y-37,161,55,GOLD);
        char word[16]={0};ADD(word,topics[i]);word[0]-=32;
        text(x+15,y,word,2,i==cursor?INK:PAPER);
    }
    rect(50,877,324,1,0x41625b);
    text(50,934,"Up / Down",1,MINT);text(192,934,"Browse topics",1,MINT);
    text(50,976,"Tab",1,MINT);text(192,976,"Next seed",1,MINT);
    text(50,1018,"F2",1,MINT);text(192,1018,"Console",1,MINT);
    scene();
    char head[64]={0};
    ADD(head,current.name);ADD(head," and the ");
    int k=length(head);ADD(head,topics[current.t]);head[k]-=32;
    text(506,398,"GUIDED STORY",0,HINT);
    char meta[80]="SEED   ";ADD(meta,decimal(current.seed));
    text(1839-width(meta,0),398,meta,0,HINT);
    if(help)usage(504,469,INK,HINT);
    else if(*story){
        text(502,478,head,5,INK);
        wrap(506,552,1818,story,3,50,INK,812);
    }else text(506,499,"Select a topic and press Enter to write.",3,INK);
    if(error)text(506,866,error,1,0x983923);
    else text(506,866,"TOPIC     /     NAME     /     SEED",0,HINT);
    rect(504,892,1336,85,0xe6ede4);
    rect(504,892,5,85,0x267365);
    if(replace){char s[33]={0};memcpy(s,editor+8,editor[2]);rect(535,910,width(s,3)+12,49,0xc1ddcf);}
    field(540,946,3,INK,0x117566);
    rect(1588,892,252,85,0x145c51);
    hot(1636,944,"Enter","Write",GOLD,PAPER);
    int x=hot(506,1032,"F1","Help",INK,HINT);
    x=hot(x,1032,"F3","Clear line",INK,HINT);
    hot(x,1032,"Esc","Exit",INK,HINT);
    text(1687,1032,"PCP-OS   /   Offline",0,HINT);
}
static void console(void){
    rect(0,0,WIDTH,HEIGHT,0x101c22);
    U gray=0xacc7ce;
    text(98,100,"RoBird",4,PAPER);
    text(278,98,"/    Guided console",2,gray);
    text(1547,98,"PCP-OS    /    Offline",1,MINT);
    rect(98,140,1724,1,0x32535f);
    text(98,203,"Topics",1,GOLD);
    for(int i=0;i<16;i++)text(270+192*(i%8),203+45*(i/8),topics[i],2,MINT);
    if(help)usage(98,364,PAPER,gray);
    else if(*story){
        char request[64]=">   ";
        ADD(request,topics[current.t]);ADD(request," ");ADD(request,current.name);
        ADD(request," ");ADD(request,decimal(current.seed));
        text(98,368,request,3,GOLD);
        int y=wrap(98,444,1775,story,3,54,PAPER,726);
        char desc[100]={0};
        ADD(desc,decimal(lastcalls));ADD(desc," Emperor calls    /    ");ADD(desc,decimal(laststeps));
        ADD(desc," steps    /    action model + story rules");
        text(98,y+71,desc,1,gray);
    }
    if(error)text(98,846,error,1,0xffaf84);
    text(98,921,">",3,GOLD);field(143,921,3,PAPER,GOLD);
    rect(98,962,1724,1,0x32535f);
    int x=hot(98,1030,"Enter","Run",GOLD,gray);
    x=hot(x,1030,"Tab","Next seed",GOLD,gray);
    x=hot(x,1030,"F1","Help",GOLD,gray);
    x=hot(x,1030,"F2","Reading view",GOLD,gray);
    hot(x,1030,"Esc","Exit",GOLD,gray);
}
static void draw(U *page){
    pixels=page;
    if(terminal)console();else book();
}
