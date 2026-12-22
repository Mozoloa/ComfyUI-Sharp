// Accelerated independent Morton path. Match NumPy FP32 and quaternion FP64 promotion.
#include <stdint.h>
#include <math.h>
#ifdef _WIN32
#include <windows.h>
#include <process.h>
#define API __declspec(dllexport)
#else
#include <pthread.h>
#define API
#endif
#include <assert.h>
typedef uint32_t U;
static U spread(U x){
    x=(x^(x<<16))&0xff0000ff;
    x=(x^(x<<8))&0x0300f00f;
    x=(x^(x<<4))&0x030c30c3;
    return (x^(x<<2))&0x09249249;
}
API U morton(U n,float *p,float *s,float *q,float *c,float *a,U *ids,U *codes){
    U count=0;
    float lo[3]={INFINITY,INFINITY,INFINITY},hi[3]={-INFINITY,-INFINITY,-INFINITY};
    for(U i=0;i<n;i++){
        if(!(a[i]*255.f+.5f>=2.f) || !isfinite(a[i]))continue;
        int valid=1;
        for(int j=0;j<3;j++)valid&=isfinite(p[3*i+j])&&isfinite(s[3*i+j])&&isfinite(c[3*i+j]);
        for(int j=0;j<4;j++)valid&=isfinite(q[4*i+j]);
        if(!valid)continue;
        ids[count++]=i;
        for(int j=0;j<3;j++){
            float v=p[3*i+j];
            lo[j]=v<lo[j]?v:lo[j];hi[j]=v>hi[j]?v:hi[j];
        }
    }
    float e=1e-5f;
    for(int j=0;j<3;j++)e=fmaxf(e,hi[j]-lo[j]);
    for(U k=0;k<count;k++){
        U code=0;
        for(int j=0;j<3;j++)code|=spread((U)((p[3*ids[k]+j]-lo[j])/e*1023.f))<<j;
        codes[k]=code;
    }
    return count;
}
typedef struct {U first,end,n;float *p,*s,*q,*c,*bounds;uint8_t *alpha;U *ids,*out;} Batch;
static U quat(float *q){
    float norm=sqrtf(q[0]*q[0]+q[1]*q[1]+q[2]*q[2]+q[3]*q[3])+1e-8f;
    float v[4];int k=0;
    for(int j=0;j<4;j++){
        v[j]=q[j]/norm;
        if(fabsf(v[j])>fabsf(v[k]))k=j;
    }
    U code=k;
    double factor=(v[k]<0?-1:1)*.7071067811865476;
    for(int j=0;j<4;j++)if(j!=k)code=(code<<10)|(U)((v[j]*factor+.5)*1023.+.5);
    return code;
}
#ifdef _WIN32
static unsigned __stdcall emit(void *arg){
#else
static void *emit(void *arg){
#endif
    Batch b=*(Batch*)arg;
    for(U k=b.first;k<b.end;k++){
        U first=k*256,count=b.n-first<256?b.n-first:256;
        float tmp[9][256];
        float *box=b.bounds+k*18;
        for(U j=0;j<count;j++){
            U id=b.ids[first+j];
            for(int r=0;r<3;r++){
                tmp[r][j]=b.p[id*3+r];
                float s=b.s[id*3+r];
                tmp[r+3][j]=s>20?20:s< -20?-20:s;
                tmp[r+6][j]=b.c[id*3+r]*.28209479177387814f+.5f;
            }
            U *dst=b.out+4*(first+j);
            dst[0]=dst[2]=dst[3]=0;
            dst[1]=quat(b.q+4*id);
        }
        for(int f=0;f<9;f++){
            float lo=tmp[f][0],hi=lo;
            for(U j=1;j<count;j++){
                float x=tmp[f][j];lo=x<=lo?x:lo;hi=x>=hi?x:hi;
            }
            int component=(f/3)*6+f%3;
            box[component]=lo;box[component+3]=hi;
            float denom=hi-lo<1e-5f?1.f:hi-lo;
            int bits=f>=6?8:f%3==1?10:11;
            int index=f<3?0:f<6?2:3;
            for(U j=0;j<count;j++){
                U *dst=b.out+4*(first+j)+index;
                *dst=(*dst<<bits)|(U)((tmp[f][j]-lo)/denom*((1<<bits)-1)+.5f);
            }
        }
        for(U j=0;j<count;j++){
            U *dst=b.out+4*(first+j)+3;
            *dst=(*dst<<8)|b.alpha[b.ids[first+j]];
        }
    }
    return 0;
}
API void emit_all(U n,float *p,float *s,float *q,float *c,uint8_t *alpha,U *ids,float *bounds,U *out,U threads){
    Batch args[8];
#ifdef _WIN32
    HANDLE workers[8];
#else
    pthread_t workers[8]; int started[8];
#endif
    assert(threads>0&&threads<=8);
    U chunks=(n+255)/256;
    for(U i=0;i<threads;i++){
        args[i]=(Batch){chunks*i/threads,chunks*(i+1)/threads,n,p,s,q,c,bounds,alpha,ids,out};
        if(i+1==threads)emit(args+i);
        else {
#ifdef _WIN32
            workers[i]=(HANDLE)_beginthreadex(NULL,0,emit,args+i,0,NULL);
            if(!workers[i]) emit(args+i);
#else
            started[i]=pthread_create(workers+i,NULL,emit,args+i)==0;
            if(!started[i]) emit(args+i);
#endif
        }
    }
    for(U i=0;i+1<threads;i++){
#ifdef _WIN32
        if(workers[i]){WaitForSingleObject(workers[i],INFINITE); CloseHandle(workers[i]);}
#else
        if(started[i]) pthread_join(workers[i],NULL);
#endif
    }
}

#include <string.h>
typedef uint8_t B;
enum { F=14,N=256 };
typedef struct {U start; uint16_t levels[F];} Chunk;
typedef struct {U n,h,count,size;} Header;
static const U bits[F]={11,10,11,2,10,10,10,11,10,11,8,8,8,8};
static const U shift[F]={21,11,0,30,20,10,0,21,11,0,24,16,8,0};
static const U word[F]={0,0,0,1,1,1,1,2,2,2,3,3,3,3};
static inline U width(U d){U n=0;while(d){d>>=1;n++;}return n;}
static inline U smaller(U a,U b){return a<b?a:b;}
static inline U limit(double v,U max){return v<1?1:v>=max?max:(U)ceil(v);}
static void levels(Chunk *c, const float *b){
    float z=fmaxf(.001f,-b[5]);
    for(int k=0;k<3;k++){
        c->levels[k]=limit(((b[k+3]-b[k])/z)/(.06/1400), (1<<bits[k])-1);
        c->levels[4+k]=127;
        c->levels[7+k]=limit((b[9+k]-b[6+k])/.025,(1<<bits[k])-1);
        c->levels[10+k]=limit((b[15+k]-b[12+k])/(2.5/255),255);
    }
    c->levels[3]=3;
    c->levels[13]=128;
}
// Each field occupies exactly width * 32 bytes. 32 rows of eight lanes.
// Bias by half a numerator unit before reciprocal multiplication. This keeps
// truncation away from boundaries. The test checks all possible field values.
static inline U rescale(U x,U m,U d){
    return (U)(((float)(x*m+(d>>1))+.5f)*(1.f/d));
}
// 32-wide differential blocks, each field stores its minimum and width.
// Each group has 28 metadata bytes followed by a multiple of four bytes.
static U encode32(const U *restrict in,B *restrict buf,const Chunk *c){
    B *at=buf;
    for(int row=0;row<256;row+=32){
        uint16_t *meta=(uint16_t*)at;at+=28;
        for(int f=0;f<F;f++){
            U m=(1<<bits[f])-1, d=c->levels[f],low=4096,high=0,v[32];
            for(int j=0;j<32;j++){
                U x=(in[4*(row+j)+word[f]]>>shift[f])&m;
                v[j]=rescale(x,d,m);
                if(v[j]<low)low=v[j];
                if(v[j]>high)high=v[j];
            }
            U w=high==low?0:width(high-low);
            meta[f]=low|(w<<12);
            if(!w)continue;
            uint64_t acc=0;
            U fill=0;
            for(int j=0;j<32;j++){
                acc|=((uint64_t)(v[j]-low))<<fill;
                fill+=w;
                if(fill>=32){
                    U a=acc;
                    memcpy(at,&a,4);at+=4;
                    acc>>=32;fill-=32;
                }
            }
        }
    }
    return at-buf;
}

// Emit a Lean v1 packet with the exact source PLY header and chunk bounds.
API U compact(const B *input,U n,U hlen,B *packet){
    Header *h=(Header*)packet;
    Chunk *chunks=(Chunk*)(h+1);
    h->n=n;h->h=hlen;h->count=(n+255)/256;
    U prefix=hlen+h->count*72;
    U offset=sizeof(Header)+sizeof(Chunk)*h->count+prefix;
    memcpy(chunks+h->count,input,prefix);
    for(U i=0;i<h->count;i++){
        Chunk *c=chunks+i;
        levels(c,(const float*)(input+hlen)+18*i);
        c->start=offset;
        const U *v=(const U*)(input+prefix)+i*1024;
        if(n-i*256<256){
            U tail[1024]={0};
            memcpy(tail,v,(n-i*256)*16);
            v=tail;
        }
        offset+=encode32(v,packet+offset,c);
    }
    memset(packet+offset,0,48);
    h->size=offset+48;
    return h->size;
}
