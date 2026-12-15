// Exact nonnegative inverted retrieval for E12. ctypes entry points take contiguous
// row-major arrays. Index storage is one 64-bit offset per feature (+1) and one
// 32-bit passage row / float32 value pair per nonzero. No postings are truncated.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <vector>

struct Posting {
    int32_t row;
    float value;
};
static_assert(sizeof(Posting) == 8);

// Keeping the next k unmasked entries is exact with the cached k + mask prefix.
template<class Emit>
static inline void select_code(const int32_t* ids, const float* vals, int cap, int k,
                               const uint8_t* mask, bool replace, bool cosine, Emit emit) {
    int dim[64], n = 0;
    float weight[64];
    double squared = 0;
    for (int j=0; j<(replace ? cap : k) && n<k && vals[j]>0; ++j) {
        if (mask[ids[j]]) continue;
        dim[n]=ids[j];
        weight[n++]=vals[j];
        squared+=double(vals[j])*vals[j];
    }
    const float scale = cosine ? float(std::max(1e-12, std::sqrt(squared))) : 1.0f;
    for (int j=0; j<n; ++j) emit(dim[j],weight[j]/scale);
}

// Two passes for exact allocation. The first computes offsets, the second writes lists.
extern "C" int64_t build_index(const int32_t* ids, const float* vals, int n, int cap,
        int k, int width, const uint8_t* mask, int replace, int cosine,
        int64_t* offsets, Posting* postings) {
    std::vector<int64_t> cursor(offsets,offsets+width);
    int64_t zeros=0;
    for (int row=0; row<n; ++row) {
        bool empty=true;
        select_code(ids+row*cap,vals+row*cap,cap,k,mask,replace,cosine && postings,
            [&](int d,float value) {
                empty=false;
                if (postings) postings[cursor[d]++]={row,value};
                else ++offsets[d+1];
            });
        zeros+=empty;
    }
    if (!postings) {
        for (int j=0; j<width; ++j) offsets[j+1]+=offsets[j];
    } else {
        for (int j=0; j<width; ++j) if (cursor[j]!=offsets[j+1]) return -1;
    }
    return zeros;
}

static inline bool better(Posting a,Posting b) {
    return a.value>b.value || (a.value==b.value && a.row<b.row);
}
static inline void offer(Posting* best, int row, float score) {
    Posting p={row,score};
    if (!better(p,best[9])) return;
    int j=9;
    while(j>0 && better(p,best[j-1])) {
        best[j]=best[j-1];
        --j;
    }
    best[j]=p;
}

extern "C" void search_index(const int64_t* offsets, const Posting* postings,
        const int32_t* ids, const float* vals, int cap, int k, const uint8_t* mask,
        int replace, int cosine, int docs, const int32_t* order, int nq,
        int32_t* out_ids, float* out_scores, int64_t* visits, double* micros) {
    std::vector<float> scores(docs,0.0f);
    std::vector<int> touched(docs);
    using Clock = std::chrono::steady_clock;
    for(int i=0; i<nq; ++i) {
        const int q=order[i];
        auto start=Clock::now();
        Posting best[10];
        for(auto& p:best) p={docs,-1.0f};
        int dims[64], nnz=0;
        float weights[64];
        int64_t work=0;
        select_code(ids+q*cap,vals+q*cap,cap,k,mask,replace,cosine,[&](int dim,float val) {
            dims[nnz]=dim;
            weights[nnz++]=val;
            work+=offsets[dim+1]-offsets[dim];
        });
        // At high activity scanning the score buffer avoids recording touched rows.
        const bool scan=work>docs/4;
        int count=0;
        for(int j=0;j<nnz;++j) {
            int d=dims[j];
            for(int64_t u=offsets[d]; u<offsets[d+1]; ++u) {
                const Posting p=postings[u];
                const float increment=weights[j]*p.value;
                if (!scan && scores[p.row]==0 && increment>0) touched[count++]=p.row;
                scores[p.row]+=increment;
            }
        }
        if(scan) {
            for(int row=0; row<docs; ++row) offer(best,row,scores[row]);
            std::fill(scores.begin(),scores.end(),0.0f);
        } else {
            for(int j=0;j<count;++j) offer(best,touched[j],scores[touched[j]]);
            if(count<10) {
                for(int row=0;row<10;++row) if(scores[row]==0) offer(best,row,0.0f);
            }
            for(int j=0;j<count;++j) scores[touched[j]]=0;
        }
        for(int j=0;j<10;++j) {
            out_ids[10*i+j]=best[j].row;
            out_scores[10*i+j]=best[j].value;
        }
        micros[i]=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        visits[i]=work;
    }
}
