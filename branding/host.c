typedef unsigned int U;
typedef unsigned long long L;
typedef void* H;
__declspec(dllimport) void __stdcall ExitProcess(U);
__declspec(dllimport) H __stdcall CreateFileA(const char*,U,U,H,U,U,H);
__declspec(dllimport) int __stdcall WriteFile(H,const void*,U,U*,H);
__declspec(dllimport) int __stdcall CloseHandle(H);

extern L raster(U*,L);
void terminate(L status){ExitProcess((U)status);}
U frame[1920*1080];
void entry(void){
 for(int i=0;i<2;i++){if(!raster(frame,i))terminate(1);
 H f=CreateFileA(i?"1.bgra":"0.bgra",0x40000000,0,0,2,0x80,0);
 U got=0;
 if(!WriteFile(f,frame,sizeof(frame),&got,0)||got!=sizeof(frame))terminate(2);
 CloseHandle(f);}terminate(0);
}
void *memset(void *d,int c,L n){volatile unsigned char *p=d;while(n--)*p++=(unsigned char)c;return d;}
void *memcpy(void *d,const void *s,L n){volatile unsigned char *p=d;const unsigned char *t=s;while(n--)*p++=*t++;return d;}
void *memmove(void *d,const void *s,L n){volatile unsigned char *p=d;const unsigned char *t=s;if(p<=t)return memcpy(d,s,n);while(n){n--;p[n]=t[n];}return d;}
int memcmp(const void *d,const void *s,L n){const unsigned char *p=d,*t=s;for(L k=0;k<n;k++)if(p[k]!=t[k])return p[k]-t[k];return 0;}

int _fltused=0;
int __CxxFrameHandler3(void){ExitProcess(79);return 1;}
