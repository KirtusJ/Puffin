#include "screen.c"
typedef unsigned long L;

extern I raster(Pixel*, L);
void terminate(I status){stop(status);}

static void flip(I order,I kb){
    unsigned int sum=0;
    for(unsigned j=0;j<1920*1080;j++)sum+=(j+1)*(buf[j]&0xffffffu);
    if(sc(16,fd,0x5003,back,0,0,0))stop(4);
    emit("IMAGE ");num(order);emit(" ");num(sum);emit("\n");
    back=1-back;buf=base+back*width*height;
    I t=us();
    for(;;){
        unsigned char e[2];
        if(sc(0,kb,(I)e,2,0,0,0)==2 && !(e[1]&1))break;
        if(us()-t>45000000)stop(7);
        for(int i=0;i<600;i++)__asm__ volatile("pause");
    }
}
void draw(void){

    emit("RELIEF Puffin\n");
    start(1920,1080);
    I kb=sc(2,(I)"/dev/kbd",0x800,0,0,0,0);if(kb<0)stop(6);
    for(int i=0;i<2;i++){
        if(!raster(buf,i))stop(21);
        flip(i,kb);
    }
    stop(0);
}
void *memset(void *d,int c,L n){volatile unsigned char *p=d;while(n--)*p++=(unsigned char)c;return d;}
void *memcpy(void *d,const void *s,L n){volatile unsigned char *p=d;const unsigned char *t=s;while(n--)*p++=*t++;return d;}
void *memmove(void *d,const void *s,L n){volatile unsigned char *p=d;const unsigned char *t=s;if(p<=t)return memcpy(d,s,n);while(n){n--;p[n]=t[n];}return d;}
int memcmp(const void *d,const void *s,L n){const unsigned char *p=d,*t=s;for(L k=0;k<n;k++)if(p[k]!=t[k])return p[k]-t[k];return 0;}
