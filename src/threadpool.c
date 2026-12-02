/* threadpool.c - small synchronous pthread pool.
 *
 * tkc_pool_for() is a barrier: it returns only after every one of the `total`
 * tasks has completed.  Concurrent calls on the same pool are safe (they are
 * serialized); re-entrant calls from inside a task fall back to serial
 * execution for that call, so they cannot deadlock.  Build with
 * -DTKC_NO_THREADS to compile the whole thing out.
 */
#include "tkc.h"

#ifndef TKC_NO_THREADS
#include <pthread.h>
#include <stdlib.h>

typedef struct {
    pthread_t *th;
    int nthreads;             /* including the calling/main thread */
    int created;              /* threads actually spawned */
    pthread_mutex_t mu;
    pthread_mutex_t call_mu;  /* serializes concurrent tkc_pool_for callers */
    pthread_cond_t cv_work;
    pthread_mutex_t wait_mu;
    pthread_cond_t cv_wait;
    unsigned work_gen;
    int shutdown;
    int pending;              /* tasks not yet finished in this generation */
    int next;                 /* next task index to claim */
    int total;
    void (*fn)(int, void *);
    void *user;
} tkc_pool;

static void *worker(void *arg) {
    tkc_pool *p = (tkc_pool*)arg;
    unsigned seen = 0;
    for (;;) {
        pthread_mutex_lock(&p->wait_mu);
        while (!p->shutdown && p->work_gen == seen)
            pthread_cond_wait(&p->cv_wait, &p->wait_mu);
        if (p->shutdown) { pthread_mutex_unlock(&p->wait_mu); tkc_gemm_cache_clear(); break; }
        seen = p->work_gen;
        pthread_mutex_unlock(&p->wait_mu);

        for (;;) {
            pthread_mutex_lock(&p->mu);
            int i = (p->next < p->total) ? p->next++ : -1;
            pthread_mutex_unlock(&p->mu);
            if (i < 0) break;
            p->fn(i, p->user);
            pthread_mutex_lock(&p->mu);
            if (--p->pending == 0) pthread_cond_broadcast(&p->cv_work);
            pthread_mutex_unlock(&p->mu);
        }
    }
    return NULL;
}

void *tkc_pool_create(int nthreads) {
    if (nthreads <= 1) return NULL;
    tkc_pool *p = (tkc_pool*)calloc(1, sizeof(tkc_pool));
    if (!p) return NULL;
    p->nthreads = nthreads;
    p->th = (pthread_t*)calloc((size_t)nthreads, sizeof(pthread_t));
    if (!p->th) { free(p); return NULL; }
    if (pthread_mutex_init(&p->mu, NULL) != 0) { free(p->th); free(p); return NULL; }
    if (pthread_mutex_init(&p->call_mu, NULL) != 0) {
        pthread_mutex_destroy(&p->mu); free(p->th); free(p); return NULL;
    }
    if (pthread_mutex_init(&p->wait_mu, NULL) != 0) {
        pthread_mutex_destroy(&p->call_mu); pthread_mutex_destroy(&p->mu);
        free(p->th); free(p); return NULL;
    }
    if (pthread_cond_init(&p->cv_work, NULL) != 0) {
        pthread_mutex_destroy(&p->wait_mu); pthread_mutex_destroy(&p->call_mu);
        pthread_mutex_destroy(&p->mu); free(p->th); free(p); return NULL;
    }
    if (pthread_cond_init(&p->cv_wait, NULL) != 0) {
        pthread_cond_destroy(&p->cv_work);
        pthread_mutex_destroy(&p->wait_mu); pthread_mutex_destroy(&p->call_mu);
        pthread_mutex_destroy(&p->mu); free(p->th); free(p); return NULL;
    }
    for (int i = 1; i < nthreads; i++) {
        if (pthread_create(&p->th[i], NULL, worker, p) != 0) break;
        p->created++;
    }
    /* main thread counts as one worker */
    p->nthreads = p->created + 1;
    if (p->created == 0) {
        pthread_cond_destroy(&p->cv_wait);
        pthread_cond_destroy(&p->cv_work);
        pthread_mutex_destroy(&p->wait_mu);
        pthread_mutex_destroy(&p->call_mu);
        pthread_mutex_destroy(&p->mu);
        free(p->th); free(p);
        return NULL;
    }
    return p;
}

void tkc_pool_for(void *pool, int total, void (*fn)(int, void *), void *user) {
    tkc_pool *p = (tkc_pool*)pool;
    if (!p || p->nthreads <= 1 || total <= 0 || !fn) {
        for (int i = 0; i < total; i++) if (fn) fn(i, user);
        return;
    }
    /* Another thread is already driving this pool: run serially rather than
     * corrupting its shared state.  A task that recursively calls the same
     * pool also lands here (trylock fails), avoiding a deadlock. */
    if (pthread_mutex_trylock(&p->call_mu) != 0) {
        for (int i = 0; i < total; i++) fn(i, user);
        return;
    }

    pthread_mutex_lock(&p->mu);
    p->fn = fn;
    p->user = user;
    p->total = total;
    p->next = 0;
    p->pending = total;
    pthread_mutex_unlock(&p->mu);

    pthread_mutex_lock(&p->wait_mu);
    p->work_gen++;
    pthread_cond_broadcast(&p->cv_wait);
    pthread_mutex_unlock(&p->wait_mu);

    /* the calling thread participates */
    for (;;) {
        pthread_mutex_lock(&p->mu);
        int i = (p->next < p->total) ? p->next++ : -1;
        pthread_mutex_unlock(&p->mu);
        if (i < 0) break;
        fn(i, user);
        pthread_mutex_lock(&p->mu);
        if (--p->pending == 0) pthread_cond_broadcast(&p->cv_work);
        pthread_mutex_unlock(&p->mu);
    }
    pthread_mutex_lock(&p->mu);
    while (p->pending > 0)
        pthread_cond_wait(&p->cv_work, &p->mu);
    pthread_mutex_unlock(&p->mu);

    pthread_mutex_unlock(&p->call_mu);
}

void tkc_pool_destroy(void *pool) {
    tkc_pool *p = (tkc_pool*)pool;
    if (!p) return;
    pthread_mutex_lock(&p->wait_mu);
    p->shutdown = 1;
    p->work_gen++;
    pthread_cond_broadcast(&p->cv_wait);
    pthread_mutex_unlock(&p->wait_mu);
    for (int i = 1; i <= p->created; i++) pthread_join(p->th[i], NULL);
    pthread_cond_destroy(&p->cv_wait);
    pthread_cond_destroy(&p->cv_work);
    pthread_mutex_destroy(&p->wait_mu);
    pthread_mutex_destroy(&p->call_mu);
    pthread_mutex_destroy(&p->mu);
    free(p->th);
    free(p);
}

void tkc_parallel_for(tkc_t *tk, int total, void (*fn)(int, void *), void *user) {
    if (!fn || total <= 0) return;
    if (tk && tk->pool && tk->cfg.threads > 1)
        tkc_pool_for(tk->pool, total, fn, user);
    else
        for (int i = 0; i < total; i++) fn(i, user);
}

#else  /* TKC_NO_THREADS */
void *tkc_pool_create(int nthreads) { (void)nthreads; return NULL; }
void tkc_pool_for(void *pool, int total, void (*fn)(int, void *), void *user) {
    (void)pool;
    for (int i = 0; i < total; i++) if (fn) fn(i, user);
}
void tkc_pool_destroy(void *pool) { (void)pool; }
void tkc_parallel_for(tkc_t *tk, int total, void (*fn)(int, void *), void *user) {
    (void)tk;
    for (int i = 0; i < total; i++) if (fn) fn(i, user);
}
#endif
